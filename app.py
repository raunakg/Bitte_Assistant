import streamlit as st
from openai import OpenAI
from dotenv import load_dotenv
import os
import base64
from typing import List, Dict, Any

load_dotenv()

st.set_page_config(page_title="Bitte Assistant", page_icon=":material/chat_bubble:", layout="centered")

st.title("Bitte Chatbot")

st.markdown("**Welcome to the Bitte Chatbot!** :wave:\n\n")

st.divider()

with st.expander("About Bitte Assistant", expanded=False):
    st.markdown(
        """
        Bitte Assistant is an AI-powered chatbot designed to help you with various tasks.
        It leverages OpenAI's powerful language models to provide accurate and helpful responses.
        """
    )

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY") or st.secrets["OPENAI_API_KEY"]
VECTOR_STORE_ID = os.getenv("VECTOR_STORE_ID") or st.secrets["VECTOR_STORE_ID"]

os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY

client = OpenAI()

if not OPENAI_API_KEY:
    st.warning("Please set your OpenAI API key in the environment variables or Streamlit secrets.")
if not VECTOR_STORE_ID:
    st.warning("Please set your Vector Store ID in the environment variables or Streamlit secrets.")

system_prompt = "You are a toxic CEO who loves things like pre-revenue or cash burn ratio."

if "previous_response_id" not in st.session_state:
    st.session_state.previous_response_id = None

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "system", "content": system_prompt}
    ]

with st.sidebar:
    st.header("User Controls")
    st.divider()
    if st.button("Clear Conversation History", use_container_width=True):
        st.session_state.messages = []
        st.session_state.previous_response_id = None
        st.rerun()



def build_input_parts(text:str, images:List[Dict[str,Any]]) -> List[Dict[str,Any]]:
    input_parts = []
    if text and text.strip():
        input_parts.append({
            "type":"input_text",
            "text":text.strip()
        })
    for img in images:
        input_parts.append({
            "type":"input_image",
            "image_url":img["data_url"]
        })
    return [{"type":"message", "role":"user","content":input_parts}] if input_parts else []

def call_responses_api(parts:List[Dict[str,Any]], previous_response_id:str=None) -> Dict[str,Any]:
    tools = [
        {"type":"file_search",
         "vector_store_ids":[VECTOR_STORE_ID],
         "max_num_results":20}
    ]
    response = client.responses.create(
        model = "gpt-5-nano",
        input=parts,
        instructions=system_prompt,
        tools=tools,
        previous_response_id=previous_response_id
    )
    return response

def get_text_output(response:Any) ->str:
    return response.output_text

for m in st.session_state.messages:
    if m["role"] == "system":
        continue
    with st.chat_message(m["role"]):
        if isinstance(m["content"], list):
            for part in m["content"]:
                if part.get("type") == "message":
                    for content_part in part.get("content", []):
                        if content_part["type"] == "input_text":
                            st.markdown(content_part["text"])
                        elif content_part["type"] == "input_image":
                            st.image(content_part["image_url"], width=100)
        else:
            st.markdown(m["content"])


uploaded = st.file_uploader("Upload an image", 
                            type=["png", "jpg", "jpeg","webp"], 
                            accept_multiple_files=True)

prompt = st.chat_input("Type your message here...")

if prompt is not None:
    images = []
    if uploaded:
        images = [
            {
                "mime_type": f"image/{f.type.split('/')[-1]}" if f.type else "image/png",
                "data_url":f"data:{f.type};base64,{base64.b64encode(f.read()).decode('utf-8')}"
            } for f in uploaded or []
        ]

    parts = build_input_parts(prompt, images)

    st.session_state.messages.append({"role":"user", "content":parts})

    with st.chat_message("user"):
        for part in parts:
            if part["type"] == "message":
                for content_part in part.get("content", []):
                    if content_part["type"] == "input_text":
                        st.markdown(content_part["text"])
                    elif content_part["type"] == "input_image":
                     
                        st.image(content_part["image_url"], width=100)
                    else:
                        st.error("Unsupported content part type.")
                

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = call_responses_api(parts, st.session_state.previous_response_id)
                output_text = get_text_output(response)
                st.markdown(output_text)
                st.session_state.messages.append({"role":"assistant", "content":output_text})

                if hasattr(response, 'id'):
                    st.session_state.previous_response_id = response.id
                else:
                    st.session_state.previous_response_id = None
            

            except Exception as e:
                st.error(f"An error occurred: {e}")



