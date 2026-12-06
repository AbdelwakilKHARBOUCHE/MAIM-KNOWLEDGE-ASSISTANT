from openai import OpenAI
from app.core.config import settings


def main():

    client = OpenAI(
        api_key=settings.apinex_api_key,
        base_url=settings.apinex_base_url,
        timeout=30
    )

    models = client.models.list()

    print("\nAVAILABLE MODELS\n")

    for model in models.data:
        print(model.id)


if __name__ == "__main__":
    main()