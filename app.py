import requests
import random
from transformers import pipeline
import gradio as gr
from datetime import datetime

# Load Hugging Face text generation model
generator = pipeline(
    "text-generation",
    model="gpt2",
    device=-1  # CPU; set to 0 for GPU
)

def get_history_event(month, day):
    url = f"https://en.wikipedia.org/api/rest_v1/feed/onthisday/events/{month}/{day}"
    headers = {
        "User-Agent": "HistoryInAMinuteApp/1.0 (https://example.com/; contact@example.com)"
    }

    try:
        response = requests.get(url, headers=headers)
        response.raise_for_status()
    except requests.RequestException as e:
        return f"⚠️ Error fetching data from Wikipedia API: {e}"

    data = response.json()
    events = data.get("events", [])
    valid_events = [e for e in events if "year" in e and "text" in e]

    if not valid_events:
        return f"⚠️ No detailed events found for {month}/{day}."

    event = random.choice(valid_events)
    year = event["year"]
    text = event["text"]

    # Better prompt for GPT-2
    prompt = f"Write a fun, short, 2-3 sentence story about this historical event:\nYear: {year}, Event: {text}\nStory:"

    try:
        full_output = generator(
            prompt,
            max_new_tokens=100,
            do_sample=True,
            temperature=0.8,
            top_p=0.9,
            num_return_sequences=1
        )[0]["generated_text"]
        
        # Extract only the story part (remove prompt repetition)
        story = full_output.replace(prompt, "").strip()
    except Exception as e:
        return f"⚠️ Error generating story: {e}"

    return f"✨ History in a Minute ✨\n\n{story}"

def history_in_minute_interface(date_str):
    try:
        dt = datetime.strptime(date_str, "%Y-%m-%d")
        month = f"{dt.month:02d}"
        day = f"{dt.day:02d}"
        return get_history_event(month, day)
    except ValueError:
        return "⚠️ Invalid date format. Use YYYY-MM-DD."

# ---------- Gradio Frontend ----------
with gr.Blocks() as demo:
    gr.Markdown("# 🎙️ History in a Minute")
    gr.Markdown("Enter a date in YYYY-MM-DD format (e.g., 2025-09-14) and get a fun historical story!")

    date_input = gr.Textbox(label="Enter Date (YYYY-MM-DD)")
    output = gr.Textbox(label="Your History Story", lines=6)

    btn = gr.Button("Get Story")
    btn.click(history_in_minute_interface, inputs=date_input, outputs=output)

# Launch the app
if __name__ == "__main__":
    demo.launch(share=True)
