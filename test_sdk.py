"""
Test script for C.A.B.E.K. Python SDK
Tests against the local backend server
"""

import asyncio
import sys
import os
import numpy as np
from pathlib import Path

# Add parent directory to path to import the SDK
sys.path.insert(0, str(Path(__file__).parent))

from cabek_sdk import CABEK, AuthenticationResult, EnrollmentResult


# Mock ECG generator for testing
def generate_mock_ecg(duration_seconds: float = 2.0, sampling_rate: int = 256, add_noise: bool = True):
    """Generate synthetic ECG signal for testing"""
    num_samples = int(duration_seconds * sampling_rate)
    t = np.linspace(0, duration_seconds, num_samples)
    
    # Create synthetic ECG with R peaks
    ecg = np.zeros(num_samples)
    heart_rate = 70  # BPM
    rr_interval = 60.0 / heart_rate  # seconds
    
    for i in range(int(duration_seconds / rr_interval)):
        peak_time = i * rr_interval
        peak_idx = int(peak_time * sampling_rate)
        
        if peak_idx < num_samples:
            # QRS complex (simplified)
            qrs_width = int(0.1 * sampling_rate)  # 100ms QRS
            for j in range(max(0, peak_idx - qrs_width//2), 
                          min(num_samples, peak_idx + qrs_width//2)):
                ecg[j] = np.exp(-((j - peak_idx) / (qrs_width/4)) ** 2)
    
    # Add P and T waves (simplified)
    for i in range(int(duration_seconds / rr_interval)):
        # P wave
        p_time = i * rr_interval - 0.16
        p_idx = int(p_time * sampling_rate)
        if 0 < p_idx < num_samples:
            p_width = int(0.08 * sampling_rate)
            for j in range(max(0, p_idx - p_width//2), 
                          min(num_samples, p_idx + p_width//2)):
                ecg[j] += 0.2 * np.exp(-((j - p_idx) / (p_width/3)) ** 2)
        
        # T wave
        t_time = i * rr_interval + 0.3
        t_idx = int(t_time * sampling_rate)
        if 0 < t_idx < num_samples:
            t_width = int(0.16 * sampling_rate)
            for j in range(max(0, t_idx - t_width//2), 
                          min(num_samples, t_idx + t_width//2)):
                ecg[j] += 0.3 * np.exp(-((j - t_idx) / (t_width/3)) ** 2)
    
    # Add noise if requested
    if add_noise:
        ecg += np.random.normal(0, 0.05, num_samples)
    
    return ecg


async def test_sdk_local():
    """Test SDK against local backend"""
    print("=" * 60)
    print("C.A.B.E.K. Python SDK Test Suite")
    print("=" * 60)
    
    # Use local backend URL
    LOCAL_API_URL = "http://localhost:8000"
    TEST_API_KEY = "test_api_key_12345"
    TEST_USER_ID = "test_user@example.com"
    
    # Initialize SDK client for local testing
    print("\n1. Initializing SDK client...")
    cabek = CABEK(
        api_key=TEST_API_KEY,
        api_url=LOCAL_API_URL,
        timeout=10.0
    )
    
    try:
        # Connect to API
        print("2. Connecting to API...")
        await cabek.connect()
        print("   ✅ Connected successfully")
        
        # Generate test ECG data
        print("\n3. Generating test ECG data...")
        enrollment_ecg = generate_mock_ecg(duration_seconds=8.0)
        auth_ecg = generate_mock_ecg(duration_seconds=2.0)
        print(f"   ✅ Generated enrollment ECG: {len(enrollment_ecg)} samples")
        print(f"   ✅ Generated auth ECG: {len(auth_ecg)} samples")
        
        # Test enrollment
        print(f"\n4. Testing user enrollment for '{TEST_USER_ID}'...")
        enrollment_result = await cabek.enroll(
            user_id=TEST_USER_ID,
            ecg_data=enrollment_ecg,
            device_type="test_device"
        )
        
        if enrollment_result.success:
            print(f"   ✅ Enrollment successful!")
            print(f"      User ID: {enrollment_result.user_id}")
            print(f"      Device ID: {enrollment_result.device_id}")
            print(f"      Message: {enrollment_result.message}")
        else:
            print(f"   ⚠️  Enrollment returned: {enrollment_result.error}")
        
        # Test authentication
        print(f"\n5. Testing authentication...")
        auth_result = await cabek.authenticate(
            ecg_data=auth_ecg,
            user_id=TEST_USER_ID
        )
        
        if auth_result.success:
            print(f"   ✅ Authentication successful!")
            print(f"      Confidence: {auth_result.confidence:.2%}")
            print(f"      Token: {auth_result.ephemeral_token[:20]}...")
            print(f"      Expires in: {auth_result.expires_ms}ms")
            print(f"      Is valid: {auth_result.is_valid()}")
        else:
            print(f"   ⚠️  Authentication returned: {auth_result.error}")
        
        # Test signal quality validation
        print(f"\n6. Testing signal quality validation...")
        
        # Good quality signal
        good_signal = generate_mock_ecg(duration_seconds=2.0, add_noise=False)
        try:
            quality_result = await cabek.validate_signal_quality(good_signal)
            print(f"   ✅ Good signal validation: {quality_result}")
        except Exception as e:
            print(f"   ⚠️  Signal validation endpoint not available: {e}")
        
        # Poor quality signal (just noise)
        poor_signal = np.random.randn(512) * 0.5
        try:
            quality_result = await cabek.validate_signal_quality(poor_signal)
            print(f"   ✅ Poor signal validation: {quality_result}")
        except Exception as e:
            print(f"   ⚠️  Signal validation endpoint not available: {e}")
        
        # Test continuous authentication
        print(f"\n7. Testing continuous authentication stream...")
        
        # Create ECG stream generator
        async def test_ecg_stream():
            """Generate 5 ECG chunks for testing"""
            for i in range(5):
                print(f"   📊 Generating ECG chunk {i+1}/5...")
                yield generate_mock_ecg(duration_seconds=0.5)  # 128 samples at 256Hz
                await asyncio.sleep(0.1)  # 10Hz rate
        
        # Set up callbacks
        auth_count = 0
        def on_auth(result):
            nonlocal auth_count
            auth_count += 1
            print(f"   🔓 Auth #{auth_count}: Confidence {result.confidence:.2%}")
        
        def on_lock(result):
            print(f"   🔒 Session locked: {result.error}")
        
        cabek.on_authenticated = on_auth
        cabek.on_locked = on_lock
        
        try:
            print("   Starting continuous auth stream (5 iterations)...")
            await cabek.start_continuous_auth(
                ecg_stream_callback=test_ecg_stream,
                user_id=TEST_USER_ID,
                auth_frequency_hz=10.0
            )
            print(f"   ✅ Continuous auth completed: {auth_count} successful auths")
        except Exception as e:
            print(f"   ⚠️  Continuous auth not fully available: {e}")
        
        # Test device management
        print(f"\n8. Testing device management...")
        device_info = await cabek.connect_device(
            device_type="smartwatch",
            connection_params={
                "model": "Test Watch",
                "firmware_version": "1.0.0",
                "sampling_rate": 256,
                "battery_level": 0.95
            }
        )
        print(f"   ✅ Device connected: {device_info.device_id}")
        print(f"      Type: {device_info.device_type}")
        print(f"      Model: {device_info.model}")
        if device_info.battery_level is not None:
            print(f"      Battery: {device_info.battery_level:.0%}")
        else:
            print(f"      Battery: N/A")
        
        # Disconnect device
        await cabek.disconnect_device(device_info.device_id)
        print(f"   ✅ Device disconnected")
        
        # Test session stats
        print(f"\n9. Testing session statistics...")
        try:
            if cabek.current_session_id:
                stats = await cabek.get_session_stats()
                print(f"   ✅ Session stats: {stats}")
            else:
                print(f"   ℹ️  No active session for stats")
        except Exception as e:
            print(f"   ⚠️  Session stats not available: {e}")
        
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        
    finally:
        # Clean up
        print(f"\n10. Cleaning up...")
        await cabek.disconnect()
        print("    ✅ Disconnected from API")
        
    print("\n" + "=" * 60)
    print("Test suite completed!")
    print("=" * 60)


async def test_quick_functions():
    """Test convenience functions"""
    print("\n" + "=" * 60)
    print("Testing Quick Functions")
    print("=" * 60)
    
    from cabek_sdk import quick_authenticate
    
    LOCAL_API_URL = "http://localhost:8000"
    TEST_API_KEY = "test_api_key_12345"
    
    # Temporarily patch the default URL for testing
    import cabek_sdk
    original_init = cabek_sdk.CABEK.__init__
    
    def patched_init(self, api_key, api_url="http://localhost:8000", timeout=30.0, auto_reconnect=True):
        original_init(self, api_key, api_url, timeout, auto_reconnect)
    
    cabek_sdk.CABEK.__init__ = patched_init
    
    try:
        print("\nTesting quick_authenticate function...")
        ecg_data = generate_mock_ecg(duration_seconds=2.0)
        
        result = await quick_authenticate(
            api_key=TEST_API_KEY,
            ecg_data=ecg_data,
            user_id="quick_test@example.com"
        )
        
        if result.success:
            print(f"✅ Quick auth successful: {result.confidence:.2%} confidence")
        else:
            print(f"⚠️  Quick auth returned: {result.error}")
            
    finally:
        # Restore original
        cabek_sdk.CABEK.__init__ = original_init


if __name__ == "__main__":
    print("\n🚀 Starting C.A.B.E.K. SDK Tests\n")
    
    # Run main test suite
    asyncio.run(test_sdk_local())
    
    # Run quick function tests
    asyncio.run(test_quick_functions())
    
    print("\n✅ All tests completed!\n")
