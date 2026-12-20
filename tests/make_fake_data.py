"""Make a small FAKE dataset with the same columns and labels as CICIoT2023.

Only for checking that the code runs end to end before you have the real data:
  python tests/make_fake_data.py fake_data
  python main.py all --data fake_data --quick --folds 3
The numbers are random, so the results mean nothing.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = [
    "flow_duration", "Header_Length", "Protocol Type", "Duration", "Rate", "Srate", "Drate",
    "fin_flag_number", "syn_flag_number", "rst_flag_number", "psh_flag_number", "ack_flag_number",
    "ece_flag_number", "cwr_flag_number", "ack_count", "syn_count", "fin_count", "urg_count",
    "rst_count", "HTTP", "HTTPS", "DNS", "Telnet", "SMTP", "SSH", "IRC", "TCP", "UDP", "DHCP",
    "ARP", "ICMP", "IPv", "LLC", "Tot sum", "Min", "Max", "AVG", "Std", "Tot size", "IAT",
    "Number", "Magnitue", "Radius", "Covariance", "Variance", "Weight",
]
LABELS = [
    "BenignTraffic", "DDoS-ICMP_Flood", "DDoS-UDP_Flood", "DDoS-TCP_Flood", "DDoS-PSHACK_Flood",
    "DDoS-SYN_Flood", "DDoS-RSTFINFlood", "DDoS-SynonymousIP_Flood", "DDoS-ICMP_Fragmentation",
    "DDoS-UDP_Fragmentation", "DDoS-ACK_Fragmentation", "DDoS-HTTP_Flood", "DDoS-SlowLoris",
    "DoS-UDP_Flood", "DoS-TCP_Flood", "DoS-SYN_Flood", "DoS-HTTP_Flood", "Mirai-greeth_flood",
    "Mirai-udpplain", "Mirai-greip_flood", "Recon-HostDiscovery", "Recon-OSScan",
    "Recon-PortScan", "Recon-PingSweep", "VulnerabilityScan", "MITM-ArpSpoofing", "DNS_Spoofing",
    "DictionaryBruteForce", "BrowserHijacking", "CommandInjection", "SqlInjection", "XSS",
    "Backdoor_Malware", "Uploading_Attack",
]


def main(out_dir="fake_data", n_files=3, rows_per_file=6000, seed=0):
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    centers = rng.normal(0, 3, size=(len(LABELS), len(FEATURES)))
    weights = np.linspace(3, 0.2, len(LABELS))   # some labels common, some rare
    weights /= weights.sum()
    for i in range(n_files):
        y = rng.choice(len(LABELS), size=rows_per_file, p=weights)
        X = centers[y] + rng.normal(0, 2.0, size=(rows_per_file, len(FEATURES)))
        X = np.exp(np.clip(X, -5, 12))           # heavy-tailed like real traffic numbers
        X[rng.random(X.shape) < 0.001] = np.inf  # a few bad values, like the real data
        df = pd.DataFrame(X, columns=FEATURES)
        df["label"] = np.array(LABELS)[y]
        df.to_csv(out / f"Merged{i + 1:02d}.csv", index=False)
    print(f"Wrote {n_files} fake CSV files to {out.resolve()}")


if __name__ == "__main__":
    main(*(sys.argv[1:2] or ["fake_data"]))
