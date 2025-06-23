from collections import deque
import time

class EnhancedTrafficSignal:
    def __init__(self, signal_id):
        self.signal_id = signal_id
        self.min_green_time = 10
        self.max_green_time = 45
        self.default_green_time = 15
        self.yellow_time = 3
        self.all_red_time = 2
        self.current_state = 'RED'
        self.remaining_time = 0
        self.vehicle_history = deque(maxlen=10)
        self.priority_mode = False
        self.last_detection_time = 0
        self.vehicle_count = 0
        self.traffic_weight = 0
        self.calculated_green_time = self.default_green_time
        self.is_active = False
        self.pending_green_time = 0
        self.last_update_time = time.time()
        self.has_emergency_vehicle = False
        self.emergency_vehicle_detected_time = 0
        self.emergency_vehicle_wait_time = 0
        # Initialize vehicle type counts
        self.vehicle_type_counts = {
            'auto': 0,
            'bike': 0,
            'bus': 0,
            'car': 0,
            'emergency_vehicles': 0,
            'truck': 0
        }
        # Initialize detection scores
        self.detection_scores = []
        # Initialize queue metrics
        self.queue_length = 0
        self.avg_wait_time = 0
        # Congestion tracking
        self.congestion_level = 'LOW'
        self.congestion_score = 0.0
        self.congestion_history = deque(maxlen=20)
        self.avg_confidence = 0.0

    def calculate_adaptive_green_time(self, vehicle_count, traffic_weight, time_of_day=None):
        """Calculate optimal green time based on traffic conditions"""
        self.vehicle_count = vehicle_count
        self.traffic_weight = traffic_weight
        
        # Base calculation
        if traffic_weight == 0:
            calculated_time = self.min_green_time
        else:
            # Scale green time based on traffic weight
            density_factor = min(traffic_weight / 5.0, 3.0)  # Max 3x multiplier
            calculated_time = self.min_green_time + (density_factor * 10)
        
        # Apply time-of-day factor
        if time_of_day:
            current_hour = time_of_day.hour
            if 7 <= current_hour <= 9 or 17 <= current_hour <= 19:  # Rush hours
                calculated_time *= 1.2
            elif 22 <= current_hour or current_hour <= 6:  # Night time
                calculated_time *= 0.8
        
        # Consider historical data
        if len(self.vehicle_history) > 3:
            avg_traffic = sum(self.vehicle_history) / len(self.vehicle_history)
            if traffic_weight > avg_traffic * 1.5:  # Heavy traffic spike
                calculated_time *= 1.3
        
        # Store history and apply constraints
        self.vehicle_history.append(traffic_weight)
        self.calculated_green_time = max(self.min_green_time, 
                                       min(int(calculated_time), self.max_green_time))
        
        return self.calculated_green_time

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
        
        # Update congestion history
        self.congestion_history.append(congestion_score)
        self.congestion_score = congestion_score
        self.congestion_level = congestion_level
        
        return congestion_level, congestion_score, color

    def get_congestion_trend(self):
        """Get congestion trend over time"""
        if len(self.congestion_history) < 2:
            return 'STABLE'
        
        recent_avg = sum(list(self.congestion_history)[-5:]) / min(5, len(self.congestion_history))
        older_avg = sum(list(self.congestion_history)[:-5]) / max(1, len(self.congestion_history) - 5)
        
        if recent_avg > older_avg * 1.2:
            return 'INCREASING'
        elif recent_avg < older_avg * 0.8:
            return 'DECREASING'
        else:
            return 'STABLE'