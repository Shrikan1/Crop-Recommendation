"""
Automated Test Suite for Functional Testing of the Crop Recommendation Web Application.
Maps directly to Table 5.2 in Chapter 5.
"""

import json
from app import app, load_rf_model

def run_functional_tests():
    client = app.test_client()
    results = []

    print("="*70)
    print("EXECUTING FUNCTIONAL TESTS FOR TABLE 5.2")
    print("="*70)

    # Test Case 1: Valid temperature, precipitation and humidity
    payload1 = {'temp': '27.2', 'precip': '730.0', 'humidity': '53.5'}
    res1 = client.post('/predict', data=json.dumps(payload1), content_type='application/json')
    data1 = res1.get_json()
    status1 = res1.status_code
    obs1 = f"HTTP {status1}: Successfully displayed crop prediction '{data1.get('recommended_crop')}' (Confidence: {data1.get('confidence_percent')}%, Season: {data1.get('crop_season')})"
    passed1 = status1 == 200 and 'recommended_crop' in data1
    results.append(('Valid temperature, precipitation and humidity', 'Display a crop prediction', obs1, passed1))
    print(f"\n[Test 1] Valid Inputs: {obs1}")

    # Test Case 2: Missing input (e.g. missing 'humidity')
    payload2 = {'temp': '27.2', 'precip': '730.0'}
    res2 = client.post('/predict', data=json.dumps(payload2), content_type='application/json')
    data2 = res2.get_json()
    status2 = res2.status_code
    obs2 = f"HTTP {status2}: Rejected request and displayed validation message: \"{data2.get('error')}\""
    passed2 = status2 == 400 and 'Missing input' in data2.get('error', '')
    results.append(('Missing input', 'Display a validation message', obs2, passed2))
    print(f"\n[Test 2] Missing Input: {obs2}")

    # Test Case 3: Nonnumeric input (e.g. string 'abc' for temperature)
    payload3 = {'temp': 'abc', 'precip': '730.0', 'humidity': '53.5'}
    res3 = client.post('/predict', data=json.dumps(payload3), content_type='application/json')
    data3 = res3.get_json()
    status3 = res3.status_code
    obs3 = f"HTTP {status3}: Rejected input with descriptive error: \"{data3.get('error')}\""
    passed3 = status3 == 400 and 'Nonnumeric input' in data3.get('error', '')
    results.append(('Nonnumeric input', 'Reject the input', obs3, passed3))
    print(f"\n[Test 3] Nonnumeric Input: {obs3}")

    # Test Case 4: Negative precipitation (e.g. precip = -150)
    payload4 = {'temp': '27.2', 'precip': '-150.0', 'humidity': '53.5'}
    res4 = client.post('/predict', data=json.dumps(payload4), content_type='application/json')
    data4 = res4.get_json()
    status4 = res4.status_code
    obs4 = f"HTTP {status4}: Rejected input with validation message: \"{data4.get('error')}\""
    passed4 = status4 == 400 and 'cannot be negative' in data4.get('error', '')
    results.append(('Negative precipitation', 'Reject the input', obs4, passed4))
    print(f"\n[Test 4] Negative Precipitation: {obs4}")

    # Test Case 5: Humidity below 0% or above 100% (e.g. humidity = 135%)
    payload5 = {'temp': '27.2', 'precip': '730.0', 'humidity': '135.0'}
    res5 = client.post('/predict', data=json.dumps(payload5), content_type='application/json')
    data5 = res5.get_json()
    status5 = res5.status_code
    obs5 = f"HTTP {status5}: Rejected input with boundary validation message: \"{data5.get('error')}\""
    passed5 = status5 == 400 and 'must be between 0% and 100%' in data5.get('error', '')
    results.append(('Humidity below 0% or above 100%', 'Reject the input', obs5, passed5))
    print(f"\n[Test 5] Invalid Humidity (>100%): {obs5}")

    # Test Case 6: Input outside documented training range (e.g. temp = 52.0 C, precip = 2800 mm)
    payload6 = {'temp': '52.0', 'precip': '2800.0', 'humidity': '92.0'}
    res6 = client.post('/predict', data=json.dumps(payload6), content_type='application/json')
    data6 = res6.get_json()
    status6 = res6.status_code
    obs6 = f"HTTP {status6}: Returned prediction with advisory warning requesting verification: \"{data6.get('warning')}\""
    passed6 = status6 == 200 and data6.get('out_of_range') is True and 'outside regional training range' in data6.get('warning', '')
    results.append(('Input outside the documented training range', 'Warn or request correction', obs6, passed6))
    print(f"\n[Test 6] Out of Training Range: {obs6}")

    # Test Case 7: Model-loading or prediction failure simulation
    import app as app_module
    original_model = app_module.model
    try:
        app_module.model = None
        app_module.model_error = "Simulated missing model weights"
        res7 = client.post('/predict', data=json.dumps(payload1), content_type='application/json')
        data7 = res7.get_json()
        status7 = res7.status_code
        obs7 = f"HTTP {status7}: Displayed controlled error response: \"{data7.get('error')}\""
        passed7 = status7 == 500 and 'Model-loading failure' in data7.get('error', '')
        results.append(('Model-loading or prediction failure', 'Display a controlled error', obs7, passed7))
        print(f"\n[Test 7] Model Failure Simulation: {obs7}")
    finally:
        app_module.model = original_model

    print("\n" + "="*70)
    print("SUMMARY TABLE 5.2 OF OBSERVED TEST RESULTS")
    print("="*70)
    for test_case, expected, observed, passed in results:
        status_txt = "PASSED" if passed else "FAILED"
        print(f"| {test_case} | {expected} | {status_txt}: {observed} |")

    return results

if __name__ == '__main__':
    run_functional_tests()
