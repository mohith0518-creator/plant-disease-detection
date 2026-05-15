import sqlite3
import os

def view_data():
    db_path = 'plant_app.db'
    if not os.path.exists(db_path):
        print(f"Error: {db_path} not found. Run app.py first to create it.")
        return

    # Connect to the SQLite database
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()

        print("--- USER TABLE ---")
        cursor.execute("SELECT id, name, email, password FROM user")
        for user in cursor.fetchall():
            print(f"ID: {user[0]} | Name: {user[1]} | Email: {user[2]} | Password: {user[3]}")

        print("\n--- AUTH LOGS ---")
        cursor.execute("SELECT * FROM auth_log ORDER BY timestamp DESC LIMIT 10")
        for log in cursor.fetchall():
            print(f"Log ID: {log[0]} | User ID: {log[1]} | Action: {log[2]} | Time: {log[3]}")
        conn.close()
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    view_data()