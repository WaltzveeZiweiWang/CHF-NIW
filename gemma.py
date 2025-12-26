from ollama import chat
import csv

# =========================
# Configuration
# =========================
MODEL = 'gemma3:4b'
csv_path = './dataset.csv'
output_csv = 'gemma_chf_predictions.csv'

feed_count = 1000       # supervised feeding (ground truth given)
mock_test_count = 500   # mock test with feedback
test_count = 500        # final evaluation (no feedback)

# =========================
# Initialize conversation
# =========================
messages = []

messages.append({
    'role': 'user',
    'content': 'You are a medical expert. I will give you patient lab data. Your job is to determine whether the patient has congestive heart failure (CHF). Reply only with 1 (yes) or 0 (no). Let’s start by learning from labeled examples.'
    # 'content': 'You are a medical expert. I will give you patient lab data.'
})

response = chat(model=MODEL, messages=messages)
print("here1")
messages.append({'role': 'assistant', 'content': response['message']['content']})
print("here2")
print("Assistant:", response['message']['content'])

# =========================
# Load data
# =========================
with open(csv_path, newline='') as csvfile:
    rows = list(csv.DictReader(csvfile))

# =========================
# PHASE 1 — FEED (TRAINING)
# =========================
print("\n--- FEED PHASE ---\n")

for row in rows[:feed_count]:
    features = {k: v for k, v in row.items() if k not in ['CHF', 'SUBJECT_ID']}
    feature_text = ", ".join([f"{k}: {v}" for k, v in features.items()])
    label = row['CHF']

    messages.append({
        'role': 'user',
        'content': f'Patient data: {feature_text}. Does this patient have CHF?'
    })
    messages.append({
        'role': 'assistant',
        'content': label
    })

# =========================
# PHASE 2 — MOCK TEST (WITH FEEDBACK)
# =========================
print("\n--- MOCK TEST PHASE ---\n")

for row in rows[feed_count:feed_count + mock_test_count]:
    features = {k: v for k, v in row.items() if k not in ['CHF', 'SUBJECT_ID']}
    feature_text = ", ".join([f"{k}: {v}" for k, v in features.items()])
    label = row['CHF']

    messages.append({
        'role': 'user',
        'content': f'Patient data: {feature_text}. Does this patient have CHF? Reply with 1 or 0.'
    })
    response = chat(model=MODEL, messages=messages)
    prediction = response['message']['content'].strip()
    messages.append({'role': 'assistant', 'content': prediction})

    print(f"Mock Test → SUBJECT_ID {row['SUBJECT_ID']} | Predicted: {prediction} | Actual: {label}")

    # Feedback loop
    messages.append({
        'role': 'user',
        'content': f'The correct answer is {label}. Did you get it right? If not, reflect and improve your understanding.'
    })
    response = chat(model=MODEL, messages=messages)
    messages.append({'role': 'assistant', 'content': response['message']['content']})

# =========================
# PHASE 3 — FINAL TEST (NO FEEDBACK)
# =========================
print("\n--- FINAL TEST PHASE ---\n")

with open(output_csv, mode='w', newline='') as outfile:
    writer = csv.writer(outfile)
    writer.writerow(['SUBJECT_ID', 'Predicted CHF', 'Actual CHF', 'Correct'])

    correct_count = 0

    for row in rows[feed_count + mock_test_count : feed_count + mock_test_count + test_count]:
        features = {k: v for k, v in row.items() if k not in ['CHF', 'SUBJECT_ID']}
        feature_text = ", ".join([f"{k}: {v}" for k, v in features.items()])
        label = row['CHF']

        messages.append({
            'role': 'user',
            'content': f'Patient data: {feature_text}. Does this patient have CHF? Reply with 1 or 0.'
        })
        response = chat(model=MODEL, messages=messages)
        prediction = response['message']['content'].strip()

        correct = prediction == label
        correct_count += int(correct)

        print(f"Test → SUBJECT_ID {row['SUBJECT_ID']} | Predicted: {prediction} | Actual: {label} | Correct: {correct}")
        writer.writerow([row['SUBJECT_ID'], prediction, label, correct])

    print(f"\n✅ Final Accuracy: {correct_count}/{test_count} = {correct_count / test_count:.2%}")
