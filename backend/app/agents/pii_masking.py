import re
from presidio_analyzer import AnalyzerEngine

analyzer = AnalyzerEngine()

VALID_ENTITIES = [
    "PERSON",
    "DATE_TIME",
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "IN_AADHAAR",
    "LOCATION",
    "CREDIT_CARD",
]


class PIIMasker:

    @staticmethod
    def _partial_mask(original: str, entity_type: str) -> str:
        """Return a human-readable partially masked version of a PII value."""

        if entity_type == "PERSON":
            # "Naseef Rahman"  →  "Nasxxx Rahxxx"
            parts = original.split()
            return " ".join(
                (p[:3] + "xxx") if len(p) > 3 else (p[:1] + "xxx")
                for p in parts
            )

        elif entity_type == "EMAIL_ADDRESS":
            # "naseef@gmail.com"  →  "nasxxx@gmail.com"
            if "@" in original:
                local, domain = original.split("@", 1)
                visible = local[:3] if len(local) >= 3 else local[:1]
                return f"{visible}xxx@{domain}"
            return "xxx@xxx"

        elif entity_type == "PHONE_NUMBER":
            # "+91 9000000001"  →  "+91 9000xxx001"
            # Masks all digits except the last 4; preserves +, spaces, hyphens.
            result = list(original)
            digit_positions = [i for i, c in enumerate(original) if c.isdigit()]
            for pos in digit_positions[:-4]:
                result[pos] = "x"
            return "".join(result)

        elif entity_type == "DATE_TIME":
            # "1995-06-15"  →  "1995-xx-xx"
            # Preserves the first 4 digits (year), masks the rest.
            result = list(original)
            digits_seen = 0
            for i, c in enumerate(original):
                if c.isdigit():
                    if digits_seen >= 4:
                        result[i] = "x"
                    digits_seen += 1
            return "".join(result)

        elif entity_type == "IN_AADHAAR":
            # "1234 5678 9012"  →  "xxxx-xxxx-9012"
            digits = re.sub(r"\D", "", original)
            return f"xxxx-xxxx-{digits[-4:]}" if len(digits) >= 4 else "xxxx"

        elif entity_type == "CREDIT_CARD":
            # "4111 1111 1111 1234"  →  "xxxx xxxx xxxx 1234"
            digits  = re.sub(r"\D", "", original)
            visible = digits[-4:] if len(digits) >= 4 else digits
            masked  = "x" * (len(digits) - len(visible)) + visible
            groups  = [masked[i:i + 4] for i in range(0, len(masked), 4)]
            return " ".join(groups)

        else:
            # Generic fallback: "SomeValue"  →  "Somxxxue"
            if len(original) <= 4:
                return "xxx"
            return original[:3] + "xxx" + original[-2:]

    @staticmethod
    def mask_text(text: str) -> str:
        """
        Detect PII in text using Presidio and replace each hit with a
        partially masked value.  Returns the masked string directly —
        no mapping or unmask step needed.
        """
        if not text:
            return ""

        analyzer_results = analyzer.analyze(
            text=text,
            entities=VALID_ENTITIES,
            language="en",
        )

        # Sort descending so replacements don't shift later indices
        results_sorted = sorted(analyzer_results, key=lambda x: x.start, reverse=True)

        masked_text = text
        for res in results_sorted:
            original_val = text[res.start:res.end]
            masked_val   = PIIMasker._partial_mask(original_val, res.entity_type)
            masked_text  = masked_text[:res.start] + masked_val + masked_text[res.end:]

        return masked_text