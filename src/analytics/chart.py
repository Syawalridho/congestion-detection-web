import matplotlib.pyplot as plt
import numpy as np


class ChartGenerator:
    def save_zone_count_bar(self, zone_counts, output_path):
        names = sorted(zone_counts.keys())
        values = [zone_counts[n] for n in names]

        plt.figure(figsize=(10, 5))
        plt.bar(names, values)
        plt.title("Jumlah Kendaraan per Zona")
        plt.xlabel("Zona")
        plt.ylabel("Jumlah Kendaraan")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(output_path, dpi=200)
        plt.close()

    def save_speed_histogram(self, speed_samples, zone_name, output_path, max_speed=80, bin_size=10):
        samples = speed_samples.get(zone_name, [])
        if len(samples) == 0:
            return False

        bins = np.arange(0, max_speed + bin_size, bin_size)

        plt.figure(figsize=(8, 5))
        plt.hist(samples, bins=bins)
        plt.title(f"Distribusi Kecepatan - {zone_name}")
        plt.xlabel("Kecepatan (km/jam)")
        plt.ylabel("Frekuensi")
        plt.grid(True, alpha=0.25)
        plt.tight_layout()
        plt.savefig(output_path, dpi=200)
        plt.close()

        return True