from app.core.config import settings

print("API KEY loaded:", bool(settings.apinex_api_key))
print("BASE URL:", settings.apinex_base_url)
print("MODEL:", repr(settings.apinex_model))