#!/usr/bin/env python3
"""
API Test Script for AiTranscript Production API

This script demonstrates how to:
1. Submit an audio URL for transcription
2. Poll the task status
3. Retrieve the final results

Usage:
    python test_api.py --url "https://example.com/audio.mp3" --key "your_api_key"
"""

import requests
import time
import json
import argparse
import sys
from urllib.parse import urljoin


class TranscriptionAPIClient:
    def __init__(self, base_url, api_key):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.session = requests.Session()
        self.session.headers.update({
            "X-API-Key": api_key,
            "Content-Type": "application/json"
        })
    
    def submit_transcription(self, audio_url):
        """Submit an audio URL for transcription."""
        endpoint = urljoin(self.base_url, "/api/v1/transcribe-url")
        payload = {"audio_url": audio_url}
        
        print(f"\n[REQUEST] POST {endpoint}")
        print(f"[PAYLOAD] {json.dumps(payload, indent=2)}")
        
        try:
            response = self.session.post(endpoint, json=payload, timeout=30)
            print(f"[RESPONSE] Status: {response.status_code}")
            print(f"[RESPONSE] Body: {json.dumps(response.json(), indent=2)}")
            
            if response.status_code not in [200, 202]:
                print(f"[ERROR] Unexpected status code: {response.status_code}")
                return None
            
            return response.json().get("task_id")
        
        except Exception as e:
            print(f"[ERROR] Failed to submit transcription: {e}")
            return None
    
    def get_task_status(self, task_id):
        """Get the status of a transcription task."""
        endpoint = urljoin(self.base_url, f"/task_status/{task_id}")
        
        try:
            response = requests.get(endpoint, timeout=10)
            
            if response.status_code != 200:
                print(f"[ERROR] Failed to get task status: {response.status_code}")
                return None
            
            return response.json()
        
        except Exception as e:
            print(f"[ERROR] Failed to query task status: {e}")
            return None
    
    def wait_for_completion(self, task_id, max_wait=600, poll_interval=2):
        """Poll task status until completion or timeout."""
        print(f"\n[POLLING] Waiting for task {task_id} to complete...")
        print(f"[CONFIG] Max wait: {max_wait}s, Poll interval: {poll_interval}s\n")
        
        start_time = time.time()
        last_state = None
        
        while True:
            elapsed = time.time() - start_time
            
            if elapsed > max_wait:
                print(f"[TIMEOUT] Task did not complete within {max_wait} seconds")
                return None
            
            status = self.get_task_status(task_id)
            if not status:
                time.sleep(poll_interval)
                continue
            
            state = status.get("state")
            current_progress = status.get("progress", 0)
            current_status = status.get("status", "")
            
            # Only print if state changed
            if state != last_state or current_progress > 0:
                print(f"[{int(elapsed):3d}s] State: {state:10s} | Progress: {current_progress:3d}% | {current_status}")
                last_state = state
            
            if state == "SUCCESS":
                print(f"\n[SUCCESS] Task completed in {elapsed:.1f} seconds")
                return status
            
            elif state == "FAILED":
                print(f"\n[FAILED] Task failed: {current_status}")
                return status
            
            elif state == "CANCELLED":
                print(f"\n[CANCELLED] Task was cancelled")
                return status
            
            time.sleep(poll_interval)
    
    def display_results(self, task_data):
        """Display transcription results in a readable format."""
        if not task_data or not task_data.get("result"):
            print("[NO RESULTS] Task result is empty")
            return
        
        result = task_data["result"]
        
        print("\n" + "=" * 80)
        print("TRANSCRIPTION RESULTS")
        print("=" * 80)
        
        # Check if cached
        if result.get("cached"):
            print("[CACHED] This result was retrieved from cache")
        
        # Display segments
        print("\n[SEGMENTS]")
        print("-" * 80)
        for i, segment in enumerate(result.get("segments", []), 1):
            speaker = segment.get("speaker", "Unknown")
            text = segment.get("text", "")
            start = segment.get("start", 0)
            end = segment.get("end", 0)
            print(f"{i:3d}. [{start:6.2f}s - {end:6.2f}s] {speaker:15s}: {text}")
        
        # Display summary
        if result.get("summary"):
            print("\n[SUMMARY]")
            print("-" * 80)
            print(result.get("summary"))
        
        # Display sentiment
        if result.get("sentiment"):
            print("\n[SENTIMENT]")
            print("-" * 80)
            print(f"Overall sentiment: {result.get('sentiment')}")
        
        print("\n" + "=" * 80)


def main():
    parser = argparse.ArgumentParser(
        description="Test the AiTranscript Production API"
    )
    parser.add_argument(
        "--url", 
        required=True,
        help="Audio URL to transcribe (e.g., https://example.com/audio.mp3)"
    )
    parser.add_argument(
        "--key",
        required=True,
        help="API key for authentication"
    )
    parser.add_argument(
        "--api",
        default="http://localhost:5000",
        help="Base API URL (default: http://localhost:5000)"
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=600,
        help="Maximum wait time in seconds (default: 600)"
    )
    
    args = parser.parse_args()
    
    print("\n" + "=" * 80)
    print("AiTranscript API Client - Test Script")
    print("=" * 80)
    print(f"[CONFIG] API URL: {args.api}")
    print(f"[CONFIG] Audio URL: {args.url}")
    print(f"[CONFIG] Timeout: {args.timeout}s")
    print("=" * 80)
    
    # Create client
    client = TranscriptionAPIClient(args.api, args.key)
    
    # Submit transcription
    task_id = client.submit_transcription(args.url)
    if not task_id:
        print("[ERROR] Failed to submit transcription")
        sys.exit(1)
    
    print(f"\n[SUCCESS] Task created: {task_id}")
    
    # Wait for completion
    result = client.wait_for_completion(task_id, max_wait=args.timeout)
    
    if result:
        # Display results
        client.display_results(result)
    else:
        print("[ERROR] Failed to get task results")
        sys.exit(1)


if __name__ == "__main__":
    main()
