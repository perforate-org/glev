"""Routing contexts for the checked-in Gleaph demo catalogs.

These are hand mirrors of the demo graph types and prepared-query descriptions, used only as
*evaluation* catalogs for cross-catalog transfer. They are not training data and are not the
source of truth for the demos (the Gleaph demo migrations/prepared files are).
"""

from __future__ import annotations

from context import (
    EdgeSpec,
    GraphSchema,
    LabelSpec,
    OperationCard,
    ParameterSpec,
    RoutingContext,
)

MOVIE_CONTEXT = RoutingContext(
    schema=GraphSchema(
        labels=(
            LabelSpec("Film", (("title", "string"), ("year", "int"), ("synopsis", "string"))),
            LabelSpec("Person", (("name", "string"),)),
            LabelSpec("Studio", (("name", "string"),)),
            LabelSpec("Genre", (("name", "string"),)),
        ),
        edges=(
            EdgeSpec("ACTED_IN", "Person", "Film"),
            EdgeSpec("DIRECTED", "Person", "Film"),
            EdgeSpec("PRODUCED_BY", "Film", "Studio"),
            EdgeSpec("HAS_GENRE", "Film", "Genre"),
            EdgeSpec("SEQUEL_OF", "Film", "Film"),
        ),
    ),
    operations=(
        OperationCard(
            "films-by-conditions",
            "List films whose release year is between the given years and whose genre matches the "
            "requested category; supports decades (1970s, 90s, 2000s), recent-year and old-film "
            "phrasings. Examples: 1970s drama, top horror movies of 2015, comedy, action, sci fi, "
            "adventure, crime, romance, fantasy, documentary.",
            (ParameterSpec("from", "int"), ParameterSpec("to", "int"), ParameterSpec("genre", "string")),
            ("title", "year"),
        ),
        OperationCard(
            "synopsis-search",
            "Full-text keyword search over film synopses for a topic, word, plot or phrase. "
            "Examples: movies about insects, a movie about space, films with sharks, time travel "
            "movie, a movie with a twist, movies with open endings, set in Europe, psychological "
            "mystery.",
            (ParameterSpec("query", "string"),),
            ("title", "year", "score"),
        ),
        OperationCard(
            "similar-films",
            "Find films semantically similar to an anchor film's synopsis embedding. Use for "
            "similar to / like / fan of a named film; the anchor is text and is encoded separately.",
            (ParameterSpec("query", "bytes"),),
            ("title", "year", "similarity"),
        ),
        OperationCard(
            "common-cast",
            "Find the people credited in both of two named films.",
            (ParameterSpec("a", "string"), ParameterSpec("b", "string")),
            ("person", "film_a", "film_b"),
        ),
        OperationCard(
            "sequel-chain",
            "Follow SEQUEL_OF edges from a named film for one to four hops, in release order.",
            (ParameterSpec("from", "string"),),
            ("title", "year"),
        ),
    ),
)

KNOWLEDGE_CONTEXT = RoutingContext(
    schema=GraphSchema(
        labels=(
            LabelSpec("Document", (("title", "string"), ("body", "string"), ("is_public", "bool"))),
            LabelSpec("Concept", (("name", "string"), ("definition", "string"))),
            LabelSpec("Person", (("name", "string"), ("role", "string"))),
            LabelSpec("Team", (("name", "string"),)),
        ),
        edges=(
            EdgeSpec("CITES", "Document", "Document"),
            EdgeSpec("ABOUT", "Document", "Concept"),
            EdgeSpec("RELATED_TO", "Concept", "Concept"),
            EdgeSpec("AUTHORED_BY", "Person", "Document"),
            EdgeSpec("OWNS", "Person", "Document"),
            EdgeSpec("BELONGS_TO", "Person", "Team"),
        ),
    ),
    operations=(
        OperationCard(
            "citation-reach",
            "Documents reachable through CITES citations from a starting document, up to a depth.",
            (ParameterSpec("start", "string"), ParameterSpec("depth", "int")),
            ("document_id", "title", "cite_edge_id"),
        ),
        OperationCard(
            "document-text-search",
            "Full-text keyword search ranking documents by the body text against a free-text query.",
            (ParameterSpec("query", "string"),),
            ("document_id", "title", "score"),
        ),
        OperationCard(
            "shortest-path",
            "Shortest RELATED_TO chain between two named concepts.",
            (ParameterSpec("from", "string"), ParameterSpec("to", "string")),
            ("concept_id", "concept"),
        ),
        OperationCard(
            "team-readable-documents",
            "Access-constrained semantic search for documents about a query that a team can read.",
            (ParameterSpec("query", "bytes"), ParameterSpec("team", "string")),
            ("document_id", "title", "score"),
        ),
        OperationCard(
            "variable-length-reach",
            "Concepts reachable from a start concept through RELATED_TO within one to three hops.",
            (ParameterSpec("start", "string"), ParameterSpec("hops", "int")),
            ("concept", "concept_id"),
        ),
    ),
)

CATALOGS = {"movie": MOVIE_CONTEXT, "knowledge": KNOWLEDGE_CONTEXT}
