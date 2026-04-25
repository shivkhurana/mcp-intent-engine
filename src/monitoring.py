from datadog import DogStatsd
import time

class Monitoring:
    def __init__(self, host='localhost', port=8125):
        self.statsd = DogStatsd(host=host, port=port)

    def track_prediction(self, latency, confidence):
        self.statsd.timing('intent_prediction.latency', latency * 1000)  # in ms
        self.statsd.gauge('intent_prediction.confidence', confidence)

    def start_timer(self):
        return time.time()

    def end_timer(self, start_time):
        return time.time() - start_time