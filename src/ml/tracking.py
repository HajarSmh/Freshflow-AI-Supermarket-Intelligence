"""Suivi MLflow tolérant aux pannes : si le serveur est injoignable, l'entraînement continue sans suivi."""
import os


class Tracker:
    def __init__(self, uri: str, experiment: str, enabled: bool = True):
        self.enabled, self.mlflow = False, None
        if not enabled:
            return
        try:
            os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")
            os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "10")
            os.environ.setdefault("MLFLOW_S3_ENDPOINT_URL", os.getenv("MINIO_ENDPOINT", "http://minio:9000"))
            os.environ.setdefault("AWS_ACCESS_KEY_ID", os.getenv("MINIO_ROOT_USER", "freshflow"))
            os.environ.setdefault("AWS_SECRET_ACCESS_KEY", os.getenv("MINIO_ROOT_PASSWORD", "freshflow123"))
            import mlflow
            if uri.startswith("http"):
                import requests
                requests.get(uri.rstrip("/") + "/health", timeout=3).raise_for_status()
            mlflow.set_tracking_uri(uri)
            mlflow.set_experiment(experiment)
            self.mlflow, self.enabled = mlflow, True
            print(f"[mlflow] suivi actif : {uri} (expérience « {experiment} »)")
        except Exception as e:                              # noqa: BLE001 : le suivi ne doit jamais bloquer l'entraînement
            print(f"[mlflow] suivi désactivé : {type(e).__name__}: {str(e)[:120]}")

    def _safe(self, fn):
        """Exécute fn() ; toute erreur désactive le suivi sans interrompre l'entraînement."""
        if not self.enabled:
            return
        try:
            fn()
        except Exception as e:                              # noqa: BLE001
            print(f"[mlflow] erreur, suivi désactivé : {type(e).__name__}: {str(e)[:120]}")
            self.enabled = False

    def start(self, name):
        self._safe(lambda: self.mlflow.start_run(run_name=name))

    def params(self, d):
        self._safe(lambda: self.mlflow.log_params({k: str(v)[:250] for k, v in d.items()}))

    def metrics(self, d):
        self._safe(lambda: self.mlflow.log_metrics({k: float(v) for k, v in d.items() if v == v}))

    def tags(self, d):
        self._safe(lambda: self.mlflow.set_tags({k: str(v)[:250] for k, v in d.items()}))

    def dict(self, obj, name):
        self._safe(lambda: self.mlflow.log_dict(obj, name))

    def end(self):
        self._safe(lambda: self.mlflow.end_run())
