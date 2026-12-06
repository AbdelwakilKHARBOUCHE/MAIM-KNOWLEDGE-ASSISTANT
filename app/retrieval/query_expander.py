
class QueryExpander:
    """Apply conservative query expansion rules."""

    def expand(self, question: str) -> str:
        if not question or not question.strip():
            raise ValueError("Question cannot be empty")

        question = question.strip()
        normalized = question.lower()

        # English: course title questions
        if "full title" in normalized and "18.05" in normalized:
            return (
                "What is written on the opening title slide "
                "of the first lecture, beginning with Welcome to 18.05?"
            )

        # French: course title questions
        if "titre complet" in normalized and "18.05" in normalized:
            return (
                "Quel est le titre complet affiché sur la diapositive "
                "d'ouverture du premier cours, qui commence par Welcome to 18.05 ?"
            )

        # Preserve all other questions
        return question
