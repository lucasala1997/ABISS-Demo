from categories.category import Category
from categories.answerable import AnswerableWithoutEvidenceCategory
from categories.answerable_with_evidence import AnswerableWithEvidenceCategory
from categories.conflicting_knowledge import ConflictingKnowledgeCategory
from categories.improper_question import ImproperQuestionCategory
from categories.lexical_vagueness import LexicalVaguenessCategory
from categories.missing_external_knowledge import MissingExternalKnowledgeCategory
from categories.missing_schema_entities import MissingSchemaEntitiesCategory
from categories.missing_schema_relationships import MissingSchemaRelationshipsCategory
from categories.missing_user_knowledge import MissingUserKnowledgeCategory
from categories.semantic_mapping_entity_ambiguity import SemanticMappingEntityAmbiguityCategory
from categories.semantic_mapping_lexical_overlap import SemanticMappingLexicalOverlapCategory
from categories.structure_ambiguity_attachment import StructureAmbiguityAttachmentCategory
from categories.structure_ambiguity_scope import StructureAmbiguityScopeCategory

def get_all_categories() -> list[Category]:
    return [
        AnswerableWithoutEvidenceCategory(),
        AnswerableWithEvidenceCategory(),
        ConflictingKnowledgeCategory(),
        ImproperQuestionCategory(),
        LexicalVaguenessCategory(),
        MissingExternalKnowledgeCategory(),
        MissingSchemaEntitiesCategory(),
        MissingSchemaRelationshipsCategory(),
        MissingUserKnowledgeCategory(),
        SemanticMappingEntityAmbiguityCategory(),
        SemanticMappingLexicalOverlapCategory(),
        StructureAmbiguityAttachmentCategory(),
        StructureAmbiguityScopeCategory(),
    ]

def get_category_by_name_and_subname(name: str, subname: str | None = None) -> Category | None:
    """Return the category with exactly this name and subname, or None if there is none.

    The match is exact on both parts. A category without a subname matches only
    subname None, and a missing subname never selects the first subcategory of a name.
    """
    for category in get_all_categories():
        if category.get_name() == name and category.get_subname() == subname:
            return category
    return None

def get_category_by_class_name(name: str) -> Category | None:
    """The category whose class is `name`, with or without the suffix "Category", or None."""
    for category in get_all_categories():
        if category.__class__.__name__ in (name, f"{name}Category"):
            return category
    return None


def categories_by_class_names(names: list[str] | None) -> list[Category]:
    """Every category for None, else the categories of the given class names (see get_category_by_class_name).

    Raises:
        ValueError: If a name is the name of no category's class.
    """
    if names is None:
        return get_all_categories()
    categories = []
    for name in names:
        category = get_category_by_class_name(name)
        if category is None:
            raise ValueError(f"Category '{name}' not found")
        categories.append(category)
    return categories
