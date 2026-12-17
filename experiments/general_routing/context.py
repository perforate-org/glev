"""Versioned routing context for a schema/catalog-conditioned Glev router.

The context is the *host-side* contract for one graph's routing decision: the graph type summary
and the operation cards (name, description, typed parameters, result shape). It is deliberately
model-agnostic; a later slice serialises it for the encoder and the canister.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Iterable

SCHEMA_VERSION = 1
PARAMETER_TYPES = {"string", "int", "float", "bool", "bytes", "any"}
_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_-]*$")


class ContextError(ValueError):
    """The routing context is not a valid, self-consistent catalog."""


@dataclass(frozen=True)
class ParameterSpec:
    name: str
    type: str = "string"
    required: bool = True

    def __post_init__(self) -> None:
        _check_name(self.name, "parameter")
        if self.type not in PARAMETER_TYPES:
            raise ContextError(f"unknown parameter type {self.type!r} for {self.name!r}")

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "type": self.type, "required": self.required}


@dataclass(frozen=True)
class OperationCard:
    id: str
    description: str
    parameters: tuple[ParameterSpec, ...] = ()
    result: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _check_name(self.id, "operation")
        if not self.description.strip():
            raise ContextError(f"operation {self.id!r} needs a description")
        names = [parameter.name for parameter in self.parameters]
        if len(names) != len(set(names)):
            raise ContextError(f"operation {self.id!r} has duplicate parameter names")

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "description": self.description,
            "parameters": [parameter.to_dict() for parameter in self.parameters],
            "result": list(self.result),
        }


@dataclass(frozen=True)
class LabelSpec:
    name: str
    properties: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        _check_name(self.name, "label")
        for property_name, property_type in self.properties:
            _check_name(property_name, "property")
            if property_type not in PARAMETER_TYPES:
                raise ContextError(
                    f"unknown property type {property_type!r} on {self.name}.{property_name}"
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "properties": [{"name": name, "type": kind} for name, kind in self.properties],
        }


@dataclass(frozen=True)
class EdgeSpec:
    name: str
    from_label: str
    to_label: str

    def __post_init__(self) -> None:
        _check_name(self.name, "edge")

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "from": self.from_label, "to": self.to_label}


@dataclass(frozen=True)
class GraphSchema:
    labels: tuple[LabelSpec, ...]
    edges: tuple[EdgeSpec, ...] = ()

    def __post_init__(self) -> None:
        # A store with no graph schema (a key-value namespace whose procedures are the
        # operations) routes with no labels.
        names = [label.name for label in self.labels]
        if len(names) != len(set(names)):
            raise ContextError("duplicate label names")
        known = set(names)
        for edge in self.edges:
            if edge.from_label not in known or edge.to_label not in known:
                raise ContextError(
                    f"edge {edge.name!r} refers to unknown labels "
                    f"{edge.from_label!r} -> {edge.to_label!r}"
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "labels": [label.to_dict() for label in self.labels],
            "edges": [edge.to_dict() for edge in self.edges],
        }


@dataclass(frozen=True)
class RoutingContext:
    schema: GraphSchema
    operations: tuple[OperationCard, ...]
    abstain_option: str = "none-of-these"
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ContextError(f"unsupported context schema version {self.schema_version}")
        if not self.operations:
            raise ContextError("a routing context needs at least one operation")
        ids = [operation.id for operation in self.operations]
        if len(ids) != len(set(ids)):
            raise ContextError("duplicate operation ids")
        if self.abstain_option in ids:
            raise ContextError("the abstain option must not be an operation id")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "graph": self.schema.to_dict(),
            "operations": [operation.to_dict() for operation in self.operations],
            "abstain_option": self.abstain_option,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "RoutingContext":
        if not isinstance(value, dict):
            raise ContextError("routing context must be an object")
        graph = value.get("graph")
        operations = value.get("operations")
        if not isinstance(graph, dict) or not isinstance(operations, list):
            raise ContextError("routing context needs graph and operations")
        schema = GraphSchema(
            labels=tuple(
                LabelSpec(
                    name=label["name"],
                    properties=tuple(
                        (prop["name"], prop["type"]) for prop in label.get("properties", [])
                    ),
                )
                for label in graph.get("labels", [])
            ),
            edges=tuple(
                EdgeSpec(edge["name"], edge["from"], edge["to"])
                for edge in graph.get("edges", [])
            ),
        )
        cards = tuple(
            OperationCard(
                id=operation["id"],
                description=operation["description"],
                parameters=tuple(
                    ParameterSpec(
                        parameter["name"],
                        parameter.get("type", "string"),
                        parameter.get("required", True),
                    )
                    for parameter in operation.get("parameters", [])
                ),
                result=tuple(operation.get("result", [])),
            )
            for operation in operations
        )
        return cls(
            schema=schema,
            operations=cards,
            abstain_option=value.get("abstain_option", "none-of-these"),
            schema_version=value.get("schema_version", SCHEMA_VERSION),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_json(cls, text: str) -> "RoutingContext":
        try:
            value = json.loads(text)
        except json.JSONDecodeError as error:
            raise ContextError(f"invalid context JSON: {error}") from error
        return cls.from_dict(value)


def _check_name(name: str, kind: str) -> None:
    if not _NAME.match(name):
        raise ContextError(f"invalid {kind} name {name!r}")


def operation_text(card: OperationCard) -> str:
    """The text a retrieval/reranker sees for one operation card."""
    parameters = ", ".join(
        f"{parameter.name}:{parameter.type}" for parameter in card.parameters
    )
    return f"{card.id}. {card.description} Parameters: {parameters}."


def schema_text(schema: GraphSchema) -> str:
    """A compact graph-type summary for retrieval and model context."""
    labels = []
    for label in schema.labels:
        properties = ", ".join(f"{name}:{kind}" for name, kind in label.properties)
        labels.append(f"{label.name}({properties})" if properties else label.name)
    edges = ", ".join(
        f"({edge.from_label})-[:{edge.name}]->({edge.to_label})" for edge in schema.edges
    )
    return f"Nodes: {'; '.join(labels)}. Edges: {edges}."


def corpus_text(context: RoutingContext) -> str:
    """Everything a model may condition on, in a deterministic order."""
    cards = "\n".join(operation_text(card) for card in context.operations)
    return f"{schema_text(context.schema)}\n{cards}"
