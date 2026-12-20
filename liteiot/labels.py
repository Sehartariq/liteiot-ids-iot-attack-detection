"""Turn the 34 CICIoT2023 labels into 8 families and into attack/normal.

CICIoT2023 has 33 attack labels plus BenignTraffic. We group them the same way
the dataset paper does: Benign, DDoS, DoS, Mirai, Recon, Spoofing, Web, BruteForce.
"""

FAMILIES = ["Benign", "DDoS", "DoS", "Mirai", "Recon", "Spoofing", "Web", "BruteForce"]

WEB_ATTACKS = {
    "sqlinjection", "xss", "uploading_attack", "backdoor_malware",
    "browserhijacking", "commandinjection",
}
SPOOFING = {"mitm-arpspoofing", "dns_spoofing"}


def clean_label(label: str) -> str:
    """Strip spaces so 'DDoS-ICMP_Flood ' and 'DDoS-ICMP_Flood' are the same."""
    return str(label).strip()


def to_family(label: str) -> str:
    """Map one of the 34 labels to one of the 8 families."""
    low = clean_label(label).lower()
    if low.startswith("benign"):
        return "Benign"
    if low.startswith("ddos"):
        return "DDoS"
    if low.startswith("dos"):
        return "DoS"
    if low.startswith("mirai"):
        return "Mirai"
    if low.startswith("recon") or low == "vulnerabilityscan":
        return "Recon"
    if low in SPOOFING:
        return "Spoofing"
    if "bruteforce" in low:
        return "BruteForce"
    if low in WEB_ATTACKS:
        return "Web"
    raise ValueError(f"Unknown CICIoT2023 label: {label!r}. Add it to liteiot/labels.py")


def to_binary(label: str) -> str:
    """Map one of the 34 labels to Benign or Attack."""
    return "Benign" if to_family(label) == "Benign" else "Attack"


def target_for_level(labels, level: int):
    """Return the label column for a level: 2 (binary), 8 (family) or 34 (exact)."""
    if level == 34:
        return labels.map(clean_label)
    if level == 8:
        return labels.map(to_family)
    if level == 2:
        return labels.map(to_binary)
    raise ValueError("level must be 2, 8 or 34")
