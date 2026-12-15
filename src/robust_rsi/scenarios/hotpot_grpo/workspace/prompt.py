"""Messages sent to the policy for an individual training question."""

SYSTEM = ("You answer questions using a private document collection. Use search to find documents and open_document "
          "to read one. Most questions need facts from two documents. When you know the answer, reply with only "
          "<answer>the answer</answer>: a short phrase, a name, a number, or yes or no.")


def training_prompt(question):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]


def training_prompts(questions):
    return [training_prompt(question) for question in questions]
