"""
Master script to run the entire Titanic analysis pipeline
"""

import subprocess
import sys
import os

def run_script(script_path, script_name):
    """Run a Python script and check for errors"""
    print(f"\n{'='*60}")
    print(f"Running {script_name}...")
    print(f"{'='*60}")
    
    try:
        result = subprocess.run([sys.executable, script_path], 
                              capture_output=True, 
                              text=True)
        print(result.stdout)
        if result.stderr:
            print("Warnings/Errors:")
            print(result.stderr)
        print(f"{script_name} completed successfully!")
        return True
    except Exception as e:
        print(f"Error running {script_name}: {e}")
        return False

def main():
    """Run the complete pipeline"""
    print("Starting Titanic Data Analysis Pipeline")
    print("="*60)
    
    # Get the scripts directory
    script_dir = os.path.join(os.path.dirname(__file__), 'scripts')
    
    # Define scripts in order
    scripts = [
        ('data_cleaning.py', 'Data Cleaning'),
        ('feature_engineering.py', 'Feature Engineering'),
        ('feature_selection.py', 'Feature Selection')
    ]
    
    # Run each script
    for script_file, script_name in scripts:
        script_path = os.path.join(script_dir, script_file)
        if os.path.exists(script_path):
            success = run_script(script_path, script_name)
            if not success:
                print(f"Stopping pipeline due to error in {script_name}")
                break
        else:
            print(f"Error: {script_path} not found!")
            break
    
    print("\n" + "="*60)
    print("Pipeline completed!")
    print("Check the 'data' folder for output files")
    print("="*60)

if __name__ == "__main__":
    main()