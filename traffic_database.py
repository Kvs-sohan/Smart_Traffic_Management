import mysql.connector
import json
import time
from datetime import datetime, timedelta
from utility import calculate_polygon_area

class TrafficDatabase:
    def __init__(self, db_config=None):
        self.db_config = db_config or {
            'host': 'localhost',
            'user': 'root',
            'password': '',
            'database': 'traffic_analyzer'
        }
        self.last_update_time = time.time()
        self.update_interval = 120  # Update every 120 seconds
        self.init_database()
        self.create_powerbi_view()
    
    def create_powerbi_view(self):
        try:
            import mysql.connector
            conn = mysql.connector.connect(**self.db_config)
            cursor = conn.cursor()
            
            # Create a view for Power BI that combines all relevant data
            cursor.execute('''
                CREATE OR REPLACE VIEW traffic_analytics_view AS
                SELECT 
                    t.signal_id,
                    t.timestamp,
                    t.vehicle_count,
                    t.traffic_weight,
                    t.green_time,
                    t.vehicle_type_counts,
                    s.min_green_time,
                    s.max_green_time,
                    s.current_state,
                    s.vehicle_history
                FROM traffic_data t
                JOIN traffic_signals s ON t.signal_id = s.signal_id
                ORDER BY t.timestamp DESC
            ''')
            
            conn.commit()
            cursor.close()
            conn.close()
        except Exception as e:
            print(f"Error creating Power BI view: {e}")
    
    def init_database(self):
        try:
            import mysql.connector
            conn = mysql.connector.connect(**self.db_config)
            cursor = conn.cursor()
            
            # Create signal_timing_logs table for logging timing changes
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS signal_timing_logs (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    signal_id INT,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    green_time INT,
                    yellow_time INT,
                    red_time INT,
                    reason VARCHAR(255) DEFAULT NULL
                )
            ''')
            
            # Create traffic_data table with specific vehicle type columns (remove FK to traffic_signals)
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS traffic_data (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    signal_id INT,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    vehicle_count INT,
                    traffic_weight FLOAT,
                    green_time INT,
                    auto_count INT DEFAULT 0,
                    bike_count INT DEFAULT 0,
                    bus_count INT DEFAULT 0,
                    car_count INT DEFAULT 0,
                    emergency_vehicles_count INT DEFAULT 0,
                    truck_count INT DEFAULT 0,
                    vehicle_type_counts JSON
                )
            ''')
            
            # Add missing columns if they don't exist (for existing tables)
            try:
                cursor.execute('ALTER TABLE traffic_data ADD COLUMN auto_count INT DEFAULT 0')
            except mysql.connector.Error as e:
                if e.errno != 1060:  # Not duplicate column name
                    print(f"Error adding auto_count: {e}")
            
            try:
                cursor.execute('ALTER TABLE traffic_data ADD COLUMN bike_count INT DEFAULT 0')
            except mysql.connector.Error as e:
                if e.errno != 1060:  # Not duplicate column name
                    print(f"Error adding bike_count: {e}")
            
            try:
                cursor.execute('ALTER TABLE traffic_data ADD COLUMN bus_count INT DEFAULT 0')
            except mysql.connector.Error as e:
                if e.errno != 1060:  # Not duplicate column name
                    print(f"Error adding bus_count: {e}")
            
            try:
                cursor.execute('ALTER TABLE traffic_data ADD COLUMN car_count INT DEFAULT 0')
            except mysql.connector.Error as e:
                if e.errno != 1060:  # Not duplicate column name
                    print(f"Error adding car_count: {e}")
            
            try:
                cursor.execute('ALTER TABLE traffic_data ADD COLUMN emergency_vehicles_count INT DEFAULT 0')
            except mysql.connector.Error as e:
                if e.errno != 1060:  # Not duplicate column name
                    print(f"Error adding emergency_vehicles_count: {e}")
            
            try:
                cursor.execute('ALTER TABLE traffic_data ADD COLUMN truck_count INT DEFAULT 0')
            except mysql.connector.Error as e:
                if e.errno != 1060:  # Not duplicate column name
                    print(f"Error adding truck_count: {e}")
            
            # Create congestion_events table (no FK to traffic_signals)
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS congestion_events (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    signal_id INT,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    severity VARCHAR(10),  -- 'LOW', 'MEDIUM', 'HIGH'
                    cause VARCHAR(255),
                    resolution_time INT
                )
            ''')
            
            conn.commit()
            cursor.close()
            conn.close()
            print("Database initialization completed successfully")
        except Exception as e:
            print(f"Error initializing database: {e}")
    
    def log_traffic_data(self, signal_id, vehicle_count, traffic_weight, green_time, vehicle_type_counts):
        try:
            import mysql.connector
            conn = mysql.connector.connect(**self.db_config)
            cursor = conn.cursor()
            
            # Ensure vehicle_type_counts has all required vehicle types
            default_counts = {
                'auto': 0,
                'bike': 0,
                'bus': 0,
                'car': 0,
                'emergency_vehicles': 0,
                'truck': 0
            }
            # Update default counts with actual counts
            default_counts.update(vehicle_type_counts)

                        
            # Log the data being sent for verification
            print(f"\n=== Database Log Entry for Signal {signal_id} ===")
            print(f"Timestamp: {datetime.now()}")
            print(f"Signal ID: {signal_id}")
            print(f"Vehicle Count: {vehicle_count}")
            print(f"Traffic Weight: {traffic_weight}")
            print(f"Green Time: {green_time}")
            print(f"Vehicle Type Counts:")
            for vehicle_type, count in default_counts.items():
                print(f"  {vehicle_type}: {count}")
            print(f"JSON Data: {json.dumps(default_counts)}")

            
            # Insert traffic data with individual vehicle type columns
            cursor.execute('''
                INSERT INTO traffic_data 
                (signal_id, vehicle_count, traffic_weight, green_time, 
                auto_count, bike_count, bus_count, car_count, emergency_vehicles_count, truck_count,
                vehicle_type_counts)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ''', (
                signal_id, vehicle_count, traffic_weight, green_time,
                default_counts['auto'], default_counts['bike'], default_counts['bus'],
                default_counts['car'], default_counts['emergency_vehicles'], default_counts['truck'],
                json.dumps(default_counts)
            ))
            
            # Update signal state if needed
            cursor.execute('''
                UPDATE traffic_signals 
                SET vehicle_history = JSON_ARRAY_APPEND(
                    COALESCE(vehicle_history, JSON_ARRAY()),
                    '$',
                    %s
                )
                WHERE signal_id = %s
            ''', (traffic_weight, signal_id))
            
            conn.commit()
            cursor.close()
            conn.close()
            
            return True
            
        except Exception as e:
            print(f"❌ Error logging traffic data: {e}")
            return False
    
    def should_update(self):
        current_time = time.time()
        if current_time - self.last_update_time >= self.update_interval:
            self.last_update_time = current_time
            return True
        return False

    def verify_database_data(self):
        """Verify that all data is being properly transferred to the database"""
        pass

    def test_data_insertion(self):
        """Test data insertion to verify all columns work"""
        pass

    def log_signal_timing_change(self, signal_id, green_time, yellow_time, red_time, reason=None):
        """Log a signal timing change to the signal_timing_logs table."""
        try:
            import mysql.connector
            conn = mysql.connector.connect(**self.db_config)
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO signal_timing_logs (signal_id, green_time, yellow_time, red_time, reason)
                VALUES (%s, %s, %s, %s, %s)
            ''', (signal_id, green_time, yellow_time, red_time, reason))
            conn.commit()
            cursor.close()
            conn.close()
        except Exception as e:
            print(f"Error logging signal timing change: {e}")

    def log_congestion_event(self, signal_id, severity, cause, resolution_time=None):
        """Log a congestion spike or anomaly event to the congestion_events table."""
        try:
            import mysql.connector
            conn = mysql.connector.connect(**self.db_config)
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO congestion_events (signal_id, severity, cause, resolution_time)
                VALUES (%s, %s, %s, %s)
            ''', (signal_id, severity, cause, resolution_time))
            conn.commit()
            cursor.close()
            conn.close()
        except Exception as e:
            print(f"Error logging congestion event: {e}")
    
    def verify_data_before_logging(self, signal_id, vehicle_count, traffic_weight, green_time, vehicle_type_counts):
        """Verify data integrity before sending to database"""
        print(f"\n=== Data Verification for Signal {signal_id} ===")
        
        # Check data types
        issues = []
        
        if not isinstance(signal_id, int) or signal_id < 0 or signal_id > 3:
            issues.append(f"Invalid signal_id: {signal_id} (should be 0-3)")
        
        if not isinstance(vehicle_count, (int, float)) or vehicle_count < 0:
            issues.append(f"Invalid vehicle_count: {vehicle_count} (should be >= 0)")
        
        if not isinstance(traffic_weight, (int, float)) or traffic_weight < 0:
            issues.append(f"Invalid traffic_weight: {traffic_weight} (should be >= 0)")
        
        if not isinstance(green_time, (int, float)) or green_time < 0:
            issues.append(f"Invalid green_time: {green_time} (should be >= 0)")
        
        if not isinstance(vehicle_type_counts, dict):
            issues.append(f"Invalid vehicle_type_counts: {vehicle_type_counts} (should be dict)")
        else:
            expected_keys = {'auto', 'bike', 'bus', 'car', 'emergency_vehicles', 'truck'}
            actual_keys = set(vehicle_type_counts.keys())
            missing_keys = expected_keys - actual_keys
            extra_keys = actual_keys - expected_keys
            
            if missing_keys:
                issues.append(f"Missing vehicle types: {missing_keys}")
            if extra_keys:
                issues.append(f"Unexpected vehicle types: {extra_keys}")
            
            # Check individual counts
            for vehicle_type, count in vehicle_type_counts.items():
                if not isinstance(count, (int, float)) or count < 0:
                    issues.append(f"Invalid count for {vehicle_type}: {count}")
        
        # Check if vehicle_count matches sum of vehicle_type_counts
        if isinstance(vehicle_type_counts, dict):
            calculated_total = sum(vehicle_type_counts.values())
            if abs(calculated_total - vehicle_count) > 0.1:  # Allow small floating point differences
                issues.append(f"Vehicle count mismatch: total={vehicle_count}, sum of types={calculated_total}")
        
        # Check if traffic_weight is reasonable
        if isinstance(vehicle_type_counts, dict):
            max_possible_weight = sum(vehicle_type_counts.get(vehicle_type, 0) * {
                'auto': 0.8, 'bike': 0.5, 'bus': 2.0, 'car': 1.0, 'emergency_vehicles': 1.5, 'truck': 2.5
            }.get(vehicle_type, 1.0) for vehicle_type in vehicle_type_counts)
            
            if traffic_weight > max_possible_weight * 1.5:  # Allow some tolerance
                issues.append(f"Traffic weight seems too high: {traffic_weight} vs max possible {max_possible_weight}")
        
        if issues:
            print("❌ Data verification failed:")
            for issue in issues:
                print(f"  - {issue}")
            return False
        else:
            print("✅ Data verification passed")
            return True

    def comprehensive_database_test(self):
        """Comprehensive test of all database functionality"""
        pass

def calculate_polygon_area(points):
    """Calculate the area of a polygon using the shoelace formula"""
    if len(points) < 3:
        return 0
    
    area = 0
    for i in range(len(points)):
        j = (i + 1) % len(points)
        area += points[i][0] * points[j][1]
        area -= points[j][0] * points[i][1]
    
    return abs(area) / 2

