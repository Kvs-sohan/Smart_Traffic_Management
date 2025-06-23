from PyQt5.QtCore import QThread, pyqtSignal

class AnalyticsThread(QThread):
    analytics_data_ready = pyqtSignal(dict)

    def __init__(self, analytics_data, signals, get_congestion_data_func):
        super().__init__()
        self.running = True
        self.analytics_data = analytics_data
        self.signals = signals
        self.get_congestion_data_func = get_congestion_data_func

    def prepare_analytics_data(self):
        """Prepares all data required for the analytics plots."""
        try:
            # Vehicle counts and green times
            vehicle_counts_data = [list(self.analytics_data['vehicle_counts'][i]) for i in range(4)]
            green_times_data = [list(self.analytics_data['green_times'][i]) for i in range(4)]

            # Traffic distribution
            vehicle_distribution = [signal.vehicle_count for signal in self.signals]

            # Average confidence scores
            avg_confidences = [signal.avg_confidence for signal in self.signals]

            # Congestion data
            congestion_data = self.get_congestion_data_func()

            return {
                'timestamps': list(self.analytics_data['timestamps']),
                'vehicle_counts': vehicle_counts_data,
                'green_times': green_times_data,
                'vehicle_distribution': vehicle_distribution,
                'avg_confidences': avg_confidences,
                'congestion_data': congestion_data,
            }
        except Exception as e:
            print(f"Error preparing analytics data: {e}")
            return None

    def run(self):
        """Main analytics thread loop"""
        while self.running:
            try:
                data = self.prepare_analytics_data()
                if data:
                    self.analytics_data_ready.emit(data)
                self.msleep(2000)  # Update every 2 seconds
            except Exception as e:
                print(f"Error in analytics thread: {e}")
                self.msleep(5000)  # Wait longer on error

    def trigger_update(self):
        """Trigger a manual update of the analytics"""
        try:
            data = self.prepare_analytics_data()
            if data:
                self.analytics_data_ready.emit(data)
        except Exception as e:
            print(f"Error in manual analytics update: {e}")

    def stop(self):
        """Stop the analytics thread"""
        self.running = False
        self.wait()