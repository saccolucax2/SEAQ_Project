import http.client
import json
import os
import socket
import threading
import time
import psutil

try:
    from codecarbon import OfflineEmissionsTracker
    HAS_CODECARBON = True
except Exception:
    HAS_CODECARBON = False

# Parametri SCI (Green Software Foundation):
# SCI = ((E * I) + M) / R   con R = 1 policy generata
# Valori di riferimento per PC/Workstation (modificabili in base all'hardware):
# TE = 300 kg CO2eq di emissioni incorporate, EL = 4 anni di vita utile
EMBODIED_TOTAL_G_CO2 = float(os.getenv("SCI_EMBODIED_G", "300000"))
LIFESPAN_SEC = float(os.getenv("SCI_LIFESPAN_SEC", str(4 * 365 * 24 * 3600)))
ITALY_GRID_G_PER_KWH = float(os.getenv("SCI_GRID_INTENSITY", "280.0"))


class _UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, socket_path: str, timeout: float = 3.0):
        super().__init__("localhost", timeout=timeout)
        self.socket_path = socket_path

    def connect(self):
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(self.socket_path)
        self.sock = sock


def _read_docker_container_stats(container_name: str, socket_path: str = "/var/run/docker.sock"):
    """Legge CPU% e RAM (MB) direttamente dal Docker Engine API per il container target."""
    if not os.path.exists(socket_path):
        return None
    conn = None
    try:
        conn = _UnixHTTPConnection(socket_path, timeout=3.0)
        conn.request("GET", f"/containers/{container_name}/stats?stream=false")
        resp = conn.getresponse()
        if resp.status != 200:
            return None
        data = json.loads(resp.read().decode("utf-8"))

        # Calcolo RAM (MB) coerente con `docker stats`
        mem_stats = data.get("memory_stats", {})
        usage = mem_stats.get("usage", 0)
        cache = mem_stats.get("stats", {}).get("inactive_file", mem_stats.get("stats", {}).get("cache", 0))
        ram_mb = max(0.0, (usage - cache) / (1024 * 1024))

        # Calcolo CPU% coerente con `docker stats`
        cpu_stats = data.get("cpu_stats", {})
        precpu_stats = data.get("precpu_stats", {})
        cpu_delta = cpu_stats.get("cpu_usage", {}).get("total_usage", 0) - precpu_stats.get("cpu_usage", {}).get("total_usage", 0)
        sys_delta = cpu_stats.get("system_cpu_usage", 0) - precpu_stats.get("system_cpu_usage", 0)
        online_cpus = cpu_stats.get("online_cpus") or len(cpu_stats.get("cpu_usage", {}).get("percpu_usage", []) or []) or (psutil.cpu_count() or 1)

        cpu_pct_total = 0.0
        cpu_pct_norm = 0.0
        if sys_delta > 0 and cpu_delta > 0:
            cpu_pct_total = (cpu_delta / sys_delta) * online_cpus * 100.0
            cpu_pct_norm = (cpu_delta / sys_delta) * 100.0

        return {
            "ram_mb": ram_mb,
            "cpu_pct_total": cpu_pct_total,
            "cpu_pct_norm": cpu_pct_norm,
            "online_cpus": online_cpus,
        }
    except Exception:
        return None
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


class InferenceTelemetry:
    """
    Context manager per profilare una singola esecuzione end-to-end:
    - RAM picco/media e CPU% picco/media del container `pac-ollama` (fallback su host psutil)
    - Energia consumata (kWh e Joule) ed emissioni operative via CodeCarbon (ITA)
    - Calcolo Software Carbon Intensity (SCI) in gCO2eq per policy
    """

    def __init__(self, target_container: str = "pac-ollama", country_iso: str = "ITA"):
        self.target_container = target_container
        self.country_iso = country_iso
        self._stop_event = threading.Event()
        self._thread = None
        self._samples = []
        self._source = "psutil_host"
        self._tracker = None
        self._t0 = 0.0
        self.metrics = {}

    def _sampler_loop(self):
        # Verifica se la Docker socket e' accessibile
        first = _read_docker_container_stats(self.target_container)
        if first is not None:
            self._source = f"docker:{self.target_container}"
            self._samples.append(first)
            while not self._stop_event.is_set():
                snap = _read_docker_container_stats(self.target_container)
                if snap is not None:
                    self._samples.append(snap)
        else:
            self._source = "psutil_host"
            n_cpus = psutil.cpu_count() or 1
            psutil.cpu_percent(interval=None)
            while not self._stop_event.is_set():
                cpu_norm = psutil.cpu_percent(interval=0.5)
                mem = psutil.virtual_memory()
                self._samples.append({
                    "ram_mb": mem.used / (1024 * 1024),
                    "cpu_pct_total": cpu_norm * n_cpus,
                    "cpu_pct_norm": cpu_norm,
                    "online_cpus": n_cpus,
                })

    def __enter__(self):
        self._t0 = time.perf_counter()
        self._samples = []
        self._stop_event.clear()

        if HAS_CODECARBON:
            try:
                self._tracker = OfflineEmissionsTracker(
                    country_iso_code=self.country_iso,
                    save_to_file=False,
                    log_level="error",
                    tracking_mode="machine",
                )
                self._tracker.start()
            except Exception:
                self._tracker = None

        self._thread = threading.Thread(target=self._sampler_loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        duration_sec = max(1e-6, time.perf_counter() - self._t0)
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=4.0)

        # Se l'operazione e' finita prima del primo sample, fai una lettura sincrona
        if not self._samples:
            snap = _read_docker_container_stats(self.target_container)
            if snap is not None:
                self._source = f"docker:{self.target_container}"
                self._samples.append(snap)
            else:
                n_cpus = psutil.cpu_count() or 1
                mem = psutil.virtual_memory()
                self._samples.append({
                    "ram_mb": mem.used / (1024 * 1024),
                    "cpu_pct_total": 0.0,
                    "cpu_pct_norm": 0.0,
                    "online_cpus": n_cpus,
                })

        ram_vals = [s["ram_mb"] for s in self._samples]
        cpu_total_vals = [s["cpu_pct_total"] for s in self._samples]
        cpu_norm_vals = [s["cpu_pct_norm"] for s in self._samples]
        online_cpus = self._samples[-1].get("online_cpus", psutil.cpu_count() or 1)

        # Energia ed emissioni operative da CodeCarbon
        energy_kwh = 0.0
        operational_g_co2 = 0.0
        energy_source = "unavailable"
        if self._tracker is not None:
            try:
                emissions_kg = self._tracker.stop() or 0.0
                final_data = getattr(self._tracker, "final_emissions_data", None)
                if final_data is not None:
                    energy_kwh = float(getattr(final_data, "energy_consumed", 0.0) or 0.0)
                else:
                    energy_kwh = float(getattr(getattr(self._tracker, "_total_energy", None), "kWh", 0.0) or 0.0)
                operational_g_co2 = float(emissions_kg) * 1000.0
                energy_source = "codecarbon"
            except Exception:
                energy_source = "codecarbon_error"

        # Fallback: se CodeCarbon non ha misurato energia, stima conservativa su TDP 45W * carico CPU medio
        if energy_kwh <= 0.0:
            avg_util = max(0.05, (sum(cpu_norm_vals) / len(cpu_norm_vals)) / 100.0)
            est_watts = 45.0 * avg_util
            energy_kwh = (est_watts * duration_sec) / 3_600_000.0
            operational_g_co2 = energy_kwh * ITALY_GRID_G_PER_KWH
            energy_source = "tdp_estimate"

        energy_joules = energy_kwh * 3_600_000.0

        # Emissioni incorporate allocate al tempo di esecuzione (M = TE * (TiR / EL) * share)
        embodied_g_co2 = EMBODIED_TOTAL_G_CO2 * (duration_sec / LIFESPAN_SEC)
        sci_g_co2 = operational_g_co2 + embodied_g_co2

        self.metrics = {
            "telemetry_source": self._source,
            "energy_source": energy_source,
            "samples_count": len(self._samples),
            "duration_monitored_sec": round(duration_sec, 4),
            "ram_peak_mb": round(max(ram_vals), 2),
            "ram_avg_mb": round(sum(ram_vals) / len(ram_vals), 2),
            "vram_peak_mb": 0.0,  # Esecuzione CPU-only
            "cpu_pct_peak_total": round(max(cpu_total_vals), 2),
            "cpu_pct_avg_total": round(sum(cpu_total_vals) / len(cpu_total_vals), 2),
            "cpu_pct_peak_norm": round(max(cpu_norm_vals), 2),
            "cpu_pct_avg_norm": round(sum(cpu_norm_vals) / len(cpu_norm_vals), 2),
            "online_cpus": online_cpus,
            "energy_kwh": round(energy_kwh, 8),
            "energy_joules": round(energy_joules, 4),
            "operational_g_co2": round(operational_g_co2, 6),
            "embodied_g_co2": round(embodied_g_co2, 6),
            "sci_g_co2_per_policy": round(sci_g_co2, 6),
        }


if __name__ == "__main__":
    with InferenceTelemetry() as tel:
        time.sleep(2.5)
    print("TELEMETRY TEST:", json.dumps(tel.metrics, indent=2))
