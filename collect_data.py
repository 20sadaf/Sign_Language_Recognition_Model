"""
Data Collection Script for Sign Language Recognition
"""

import argparse
from sign_language_model import DataCollector

def main():
    parser = argparse.ArgumentParser(description='Collect training data for Sign Language Recognition')
    parser.add_argument('--label', type=str, required=True,
                       help='Label for the sign (e.g., A, B, Hello)')
    parser.add_argument('--samples', type=int, default=100,
                       help='Number of samples to collect')
    
    args = parser.parse_args()
    
    collector = DataCollector()
    collector.collect_data(args.label, args.samples)
    
    print(f"\nData collection completed for '{args.label}'")

if __name__ == "__main__":
    main()

