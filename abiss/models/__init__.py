"""Model adapters: the base class in models/model.py and the vLLM adapter in models/model_vllm.py.

The stated-answer rule of the two-step call is in models/stated_answer.py, which imports
neither vLLM nor torch. The API backends, for tested systems and for the council, are in models/api_backends.py,
models/model_openai_compatible.py and models/model_provider_api.py.

Every answer, stated in the free answer or copied into its JSON format, is validated as the model
wrote it, so this package does not clean or repair JSON.
"""
