import time

try:
    import openai
except ImportError:
    # Allow dependency to be optional
    openai = None


def get_chat_response(
    prompt,
    api_key,
    model="gpt-4-0613",
    temperature=0,
    max_tokens=256,
    n=1,
    patience=10000000,
    sleep_time=0,
    system_prompt=None,
    **kwargs
):
    """Run a query through an OpenAI model. `temperature` or `max_tokens` given as None is left out
    of the request, as reasoning models reject both; `kwargs` go to the request as they are (e.g.
    `max_completion_tokens`, `reasoning_effort`)."""
    if temperature is not None:
        kwargs["temperature"] = temperature
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens

    messages = [
        {"role": "user", "content": prompt},
    ]
    if system_prompt is not None:
        messages = [
            {"role": "system", "content": system_prompt}
        ] + messages

    client = openai.OpenAI(
        api_key=api_key,
    )
    while patience > 0:
        patience -= 1
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                n=n,
                **kwargs
            )
            if n == 1:
                prediction = response.choices[0].message.content.strip()
                if prediction != "" and prediction != None:
                    return prediction
            else:
                prediction = [choice.message.content.strip() for choice in response.choices]
                if prediction[0] != "" and prediction[0] != None:
                    return prediction

        except Exception as e:
            if "Rate limit" not in str(e):
                print(e)

            if "Please reduce the length of the messages" in str(e):
                print("!!Reduce prompt size")
                # reduce input prompt and keep the tail
                new_size = int(len(prompt) * 0.9)
                new_start = len(prompt) - new_size
                prompt = prompt[new_start:]
                messages = [
                    {"role": "user", "content": prompt},
                ]

            if sleep_time > 0:
                time.sleep(sleep_time)
    return ""

