from openai import OpenAI
from app.core.config import settings


def main():
    client = OpenAI(
        api_key=settings.apinex_api_key,
        base_url=settings.apinex_base_url,
        timeout=60
    )

    response = client.chat.completions.create(
        model=settings.apinex_model,
        messages=[
            {
                "role": "system",
                "content": "You are an academic research assistant."
            },
            {
                "role": "user",
                "content": (
                    "Explain the difference between a Markov chain "
                    "and a Poisson process in French."
                )
            }
        ],
        temperature=0.2
    )

    print("\nMODEL RESPONSE:\n")
    print(response.choices[0].message.content)


if __name__ == "__main__":
    main()