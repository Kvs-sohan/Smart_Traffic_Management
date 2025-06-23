from PyQt5.QtCore import QThread, pyqtSignal
import time

class CongestionAnalysisThread(QThread):
    congestion_updated = pyqtSignal(int, str, float, str)  # signal_idx, level, score, color
    
    def __init__(self):
        super().__init__()
        self.running = True
        self.signal_data = {}  # Store signal data for analysis
        self.analysis_interval = 2.0  # Analyze every 2 seconds
        self.last_analysis_time = time.time()
        
    def update_signal_data(self, signal_idx, vehicle_count, traffic_weight, area_size):
        """Update signal data for congestion analysis"""
        self.signal_data[signal_idx] = {
            'vehicle_count': vehicle_count,
            'traffic_weight': traffic_weight,
            'area_size': area_size,
            'timestamp': time.time()
        }
    
    def calculate_congestion_level(self, vehicle_count, traffic_weight, area_size=1000):
        """Calculate congestion level based on traffic density"""
        # Calculate traffic density (vehicles per unit area)
        if area_size > 0:
            density = vehicle_count / area_size
        else:
            density = vehicle_count / 1000  # Default area size
        
        # Calculate weighted density (considering vehicle types)
        weighted_density = traffic_weight / area_size if area_size > 0 else traffic_weight / 1000
        
        # For large areas, use a different approach - focus more on absolute vehicle count
        # and traffic weight rather than just density
        if area_size > 50000:  # Large detection areas
            # Use a combination of density and absolute counts
            congestion_score = (density * 1000000) + (vehicle_count * 0.5) + (traffic_weight * 0.3)
        else:
            # Original formula for smaller areas
            congestion_score = (density * 0.3 + weighted_density * 0.7) * 1000
        
        # More realistic thresholds for traffic congestion
        if congestion_score < 2:
            congestion_level = 'LOW'
            color = 'green'
        elif congestion_score < 8:
            congestion_level = 'MODERATE'
            color = 'orange'
        elif congestion_score < 20:
            congestion_level = 'HIGH'
            color = 'red'
        else:
            congestion_level = 'SEVERE'
            color = 'darkred'
        
        return congestion_level, congestion_score, color
    
    def run(self):
        """Main analysis loop"""
        while self.running:
            try:
                current_time = time.time()
                
                # Only analyze if enough time has passed
                if current_time - self.last_analysis_time >= self.analysis_interval:
                    self.last_analysis_time = current_time
                    
                    # Analyze each signal's congestion
                    for signal_idx, data in self.signal_data.items():
                        # Only analyze if data is recent (within last 5 seconds)
                        if current_time - data['timestamp'] <= 5.0:
                            congestion_level, congestion_score, color = self.calculate_congestion_level(
                                data['vehicle_count'], 
                                data['traffic_weight'], 
                                data['area_size']
                            )
                            
                            # Emit the result to update UI
                            self.congestion_updated.emit(signal_idx, congestion_level, congestion_score, color)
                
                # Sleep to prevent excessive CPU usage
                self.msleep(500)  # Check every 500ms
                
            except Exception as e:
                print(f"Error in congestion analysis thread: {e}")
                self.msleep(1000)  # Wait longer on error
    
    def stop(self):
        """Stop the analysis thread"""
        self.running = False
        self.wait()
