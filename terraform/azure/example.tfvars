# cp example.tfvars terraform.tfvars, then put in your own values.
subscription_id = "00000000-0000-0000-0000-000000000000"

# See the model catalog in the portal: not every region has every model, and a free
# subscription may have no quota for some of them.
chat_model = {
  name     = "gpt-5.4-nano"
  version  = "2026-03-17"
  capacity = 50
}
openai_api_version = "2024-10-21"

# Not measured for text-embedding-3-small yet, see eval/README.md.
score_threshold = 0.3
