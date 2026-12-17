"""
Database connection and setup for SQLite
Stores prediction history
"""

import sqlite3
import os
from datetime import datetime
import json

class DatabaseManager:
    """Manages SQLite database connections and operations"""
    
    def __init__(self, db_path="database/cifake.db"):
        """
        Initialize database connection
        
        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = db_path
        self._ensure_db_directory()
        self._create_tables()
    
    def _ensure_db_directory(self):
        """Ensure database directory exists"""
        db_dir = os.path.dirname(self.db_path)
        if db_dir and not os.path.exists(db_dir):
            os.makedirs(db_dir)
    
    def _create_tables(self):
        """Create necessary tables if they don't exist"""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        # Create predictions table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                prediction TEXT NOT NULL,
                confidence REAL NOT NULL,
                timestamp DATETIME NOT NULL,
                image_path TEXT NOT NULL,
                heatmap_path TEXT,
                class_probabilities TEXT,
                processing_time_ms REAL,
                model_version TEXT
            )
        ''')
        
        # Create index for faster queries
        cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_timestamp 
            ON predictions(timestamp)
        ''')
        
        conn.commit()
        conn.close()
        print("✅ Database tables created/verified")
    
    def get_connection(self):
        """Get database connection"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row  # Return rows as dictionaries
        return conn
    
    def insert_prediction(self, prediction_data):
        """
        Insert a new prediction record
        
        Args:
            prediction_data: Dictionary with prediction results
            
        Returns:
            int: ID of inserted record
        """
        conn = self.get_connection()
        cursor = conn.cursor()
        
        # Convert class probabilities to JSON
        class_probs = json.dumps(prediction_data.get('class_probabilities', {}))
        
        cursor.execute('''
            INSERT INTO predictions 
            (filename, prediction, confidence, timestamp, image_path, 
             heatmap_path, class_probabilities, processing_time_ms, model_version)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            prediction_data.get('filename', 'unknown'),
            prediction_data['prediction'],
            prediction_data['confidence'],
            datetime.now(),
            prediction_data.get('image_path', ''),
            prediction_data.get('heatmap_path', ''),
            class_probs,
            prediction_data.get('processing_time_ms', 0),
            prediction_data.get('model_version', 'resnet50_v1')
        ))
        
        conn.commit()
        prediction_id = cursor.lastrowid
        conn.close()
        
        return prediction_id
    
    def get_recent_predictions(self, limit=10, model_name=None):
        """
        Get recent predictions filtered by model
        """
        conn = self.get_connection()
        cursor = conn.cursor()
        
        if model_name:
            cursor.execute('''
                SELECT * FROM predictions 
                WHERE model_version LIKE ?
                ORDER BY timestamp DESC 
                LIMIT ?
            ''', (f'{model_name}%', limit))
        else:
            cursor.execute('''
                SELECT * FROM predictions 
                ORDER BY timestamp DESC 
                LIMIT ?
            ''', (limit,))
        
        rows = cursor.fetchall()
        conn.close()
        
        predictions = []
        for row in rows:
            pred = dict(row)
            if pred['class_probabilities']:
                pred['class_probabilities'] = json.loads(pred['class_probabilities'])
            predictions.append(pred)
        
        return predictions
    
    def get_prediction_by_id(self, prediction_id):
        """
        Get prediction by ID
        
        Args:
            prediction_id: ID of prediction
            
        Returns:
            dict: Prediction record or None
        """
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute('SELECT * FROM predictions WHERE id = ?', (prediction_id,))
        row = cursor.fetchone()
        conn.close()
        
        if row:
            pred = dict(row)
            if pred['class_probabilities']:
                pred['class_probabilities'] = json.loads(pred['class_probabilities'])
            return pred
        return None
    
    def get_stats(self, days=7, model_name=None):
        """
        Get statistics for dashboard with REAL/FAKE breakdown over time
        """
        conn = self.get_connection()
        cursor = conn.cursor()
        
        # Base query with optional model filter
        model_filter = ""
        model_params = []
        if model_name:
            model_filter = " AND model_version LIKE ?"
            model_params.append(f'{model_name}%')
        
        # Total predictions (all time, filtered by model)
        cursor.execute(f'SELECT COUNT(*) FROM predictions WHERE 1=1{model_filter}', model_params)
        total = cursor.fetchone()[0]
        
        # Recent predictions (last N days, filtered by model)
        recent_params = [f'-{days} days'] + model_params
        cursor.execute(f'''
            SELECT COUNT(*) FROM predictions 
            WHERE timestamp >= datetime('now', ?){model_filter}
        ''', recent_params)
        recent_total = cursor.fetchone()[0]
        
        # Fake vs Real counts (last N days, filtered by model)
        cursor.execute(f'''
            SELECT prediction, COUNT(*) 
            FROM predictions 
            WHERE timestamp >= datetime('now', ?){model_filter}
            GROUP BY prediction
        ''', recent_params)
        
        fake_count = 0
        real_count = 0
        for row in cursor.fetchall():
            if row[0] == 'FAKE':
                fake_count = row[1]
            else:
                real_count = row[1]
        
        # Average confidence (last N days, filtered by model)
        cursor.execute(f'''
            SELECT AVG(confidence) FROM predictions 
            WHERE timestamp >= datetime('now', ?){model_filter}
        ''', recent_params)
        avg_confidence = cursor.fetchone()[0] or 0
        
        # Daily trends with REAL/FAKE breakdown (last N days)
        cursor.execute(f'''
            SELECT 
                date(timestamp) as date,
                SUM(CASE WHEN prediction = 'REAL' THEN 1 ELSE 0 END) as real_count,
                SUM(CASE WHEN prediction = 'FAKE' THEN 1 ELSE 0 END) as fake_count,
                COUNT(*) as total
            FROM predictions 
            WHERE timestamp >= datetime('now', ?){model_filter}
            GROUP BY date(timestamp)
            ORDER BY date(timestamp)
        ''', [f'-{days} days'] + model_params)
        
        trends = [
            {
                "date": row[0],
                "real": row[1],
                "fake": row[2],
                "total": row[3]
            }
            for row in cursor.fetchall()
        ]
        
        conn.close()
        
        return {
            "total_predictions": total,
            "recent_total": recent_total,
            "fake_count": fake_count,
            "real_count": real_count,
            "avg_confidence": avg_confidence,
            "trends": trends
        }
    
    def delete_old_records(self, days=30):
        """
        Delete records older than specified days
        
        Args:
            days: Delete records older than this many days
        """
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            DELETE FROM predictions 
            WHERE timestamp < datetime('now', ?)
        ''', (f'-{days} days',))
        
        deleted = cursor.rowcount
        conn.commit()
        conn.close()
        
        print(f"🗑️  Deleted {deleted} old records")
        return deleted
    def delete_prediction(self, prediction_id):
        """
        Delete prediction by ID
        """
        conn = self.get_connection()
        cursor = conn.cursor()

        try:
            cursor.execute(
                "DELETE FROM predictions WHERE id = ?",
                (prediction_id,)
            )
            conn.commit()

            return cursor.rowcount > 0

        except Exception as e:
            print(f"Error deleting prediction: {e}")
            return False

        finally:
            conn.close()

    def delete_prediction_files(self, prediction_id):
        """
        Delete associated image and heatmap files
        """

        prediction = self.get_prediction_by_id(prediction_id)
        print("DEBUG PREDICTION:", prediction) 
        if not prediction:
            return

        base_dir = os.getcwd()  # project root

        # --- Delete uploaded image ---
        image_path = prediction.get("image_path")
        if image_path:
            full_image_path = os.path.join(base_dir, image_path)
            if os.path.exists(full_image_path):
                try:
                    os.remove(full_image_path)
                    print(f"🗑 Deleted upload: {full_image_path}")
                except Exception as e:
                    print(f"Error deleting upload: {e}")

        # --- Delete heatmap ---
        heatmap_path = prediction.get("heatmap_path")
        if heatmap_path:
            full_heatmap_path = os.path.join(base_dir, heatmap_path)
            if os.path.exists(full_heatmap_path):
                try:
                    os.remove(full_heatmap_path)
                    print(f"🗑 Deleted heatmap: {full_heatmap_path}")
                except Exception as e:
                    print(f"Error deleting heatmap: {e}")

    def get_predictions_older_than(self, days):
        """
        Get predictions older than given days
        """
        conn = self.get_connection()
        cursor = conn.cursor()

        cursor.execute("""
            SELECT * FROM predictions
            WHERE timestamp < datetime('now', ?)
        """, (f"-{days} days",))

        rows = cursor.fetchall()
        conn.close()

        predictions = []
        for row in rows:
            pred = dict(row)
            if pred["class_probabilities"]:
                pred["class_probabilities"] = json.loads(pred["class_probabilities"])
            predictions.append(pred)

        return predictions

# Singleton instance
db_manager = DatabaseManager()