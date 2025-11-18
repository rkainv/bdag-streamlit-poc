import streamlit as st
import json, time
import asyncio
from shared_python_library.snowflake.snowflake_connection import get_session
from snowflake.snowpark import Session
from snowflake.ml.registry import Registry
from snowflake.cortex import complete, CompleteOptions, ConversationMessage
import pandas as pd
from typing import Iterator



st.set_page_config(page_title="AI Chat Console", layout="wide")
st.sidebar.title("AI Console")




@st.cache_resource
def load_session_and_registry() -> tuple[Session, Registry]:
    session = asyncio.run(get_session())
    registry  = Registry(session=session, 
                database_name="SCHADEN_DIS_DB", 
                schema_name="PROMPT_REGISTRY"
               )
    return session, registry

@st.cache_data
def load_models() -> pd.DataFrame:
    # Get df with info about all prompt models
    return registry.show_models()

@st.cache_data
def load_versions(selected_chat : str) -> pd.DataFrame:
    # Get versions df of chosen model 
    return registry.get_model(selected_chat).show_versions()

@st.cache_data
def get_prompt_params(version_df: pd.DataFrame, selected_chat_version: str)-> list:
    # Get prompt params for selceted model verisoin
    prompt_params_str = version_df.loc[version_df['name']==selected_chat_version, 'metadata'].values[0]
    prompt_params = json.loads(prompt_params_str)["prompt_parameters"]
    return prompt_params

@st.cache_resource
def get_mv(selected_chat: str, selected_chat_version: str):
        return registry.get_model(selected_chat).version(selected_chat_version)


@st.cache_data
def get_claim_context_ids() -> pd.DataFrame:
    return session.sql("""
        SELECT ID
        FROM SCHADEN_DIS_DB.LAB_BDSCHAD_SNOWFLAKE_NONPROD_DIS_SH.CLAIM_CONTEXT
    """).collect()


@st.cache_data
def get_claim_context(selected_claim_context_id: str) -> str:
    return session.sql(f"""
        SELECT *
        FROM SCHADEN_DIS_DB.LAB_BDSCHAD_SNOWFLAKE_NONPROD_DIS_SH.CLAIM_CONTEXT
        WHERE ID = '{selected_claim_context_id}'
    """).to_pandas().iloc[0].to_json()

    
# Takes an iterator and outputs as a stream
def stream_inline(iterator: Iterator[str]):
    placeholder = st.empty()
    text = ""

    for chunk in iterator:
        text += chunk
        placeholder.write(text)
        #time.sleep(0.02)
    return text


session, registry = load_session_and_registry()

chat_types = load_models()['name']

# Initialize session state for chat history
if "messages" not in st.session_state:
    st.session_state.messages = {c: [] for c in chat_types}

# Select chat
selected_chat = st.sidebar.selectbox(
    "Choose a chat",
    chat_types.str.replace("_PROMPT", ""),
) + "_PROMPT"

    

# Display chat history of selected chat
chat_history : list[ConversationMessage] = st.session_state.messages[selected_chat]
for msg in chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


version_df = load_versions(selected_chat)

# Select version
selected_chat_version = st.sidebar.selectbox(
    "Choose a version",
    version_df['name']  
) 

prompt_params = get_prompt_params(version_df, selected_chat_version)


# Runs inference on prompt model and calls complete with parameters. Displays and saves response 
def get_answer(chat_messages_str: str, claim_context: str) -> None:
    input_df = pd.DataFrame(
        {
            "chat_messages": [chat_messages_str],
            "claim_context": [selected_claim_context_str]  
        }
    )
      
    mv = get_mv(selected_chat, selected_chat_version)
    prompt_df = mv.run(input_df, function_name='CREATE_PROMPTS')
    
    final_prompt : list[ConversationMessage] = json.loads(prompt_df["prompt"].iloc[0])

    
    options = CompleteOptions(temperature=float(prompt_df['temperature'].iloc[0]),
                              max_tokens=int(prompt_df['max_tokens'].iloc[0]),
                             )
    start = time.perf_counter()
    answer = complete(model="claude-4-sonnet", 
                      prompt=final_prompt,
                      options=options,
                      session=session,
                      stream=True
                     )
    end = time.perf_counter()
    st.write(f"Complete call returned in: {end - start:.4f} seconds")
    # Display response
    with st.chat_message("assistant"):
        #st.markdown(answer)
        
        #answer = stream_inline(answer)
        start = time.perf_counter()
        
        answer = st.write_stream(answer)
        end = time.perf_counter()
        st.write(f"Stream finished outputing in: {end - start:.4f} seconds")

        # Append assistant message
        chat_history.append(ConversationMessage(role="assistant", content=answer))
    
        
    st.session_state.messages[selected_chat] = chat_history




#Depending on Chat type and model version get claim context and chat
selected_claim_context_str = ""
chat_messages_str = ""

if 'claim_context' in prompt_params:

    claim_context_ids = get_claim_context_ids()
    
    selected_claim_context_id = st.sidebar.selectbox(
        "Choose a claim context",
        claim_context_ids
    )

    selected_claim_context_str = get_claim_context(selected_claim_context_id)
    
   
if 'chat_messages' in prompt_params:
    
    user_input = st.chat_input("Type your message...")
    
    if user_input:
        # Append user message
        chat_history.append(ConversationMessage(role="user", content=user_input))
    
        # Display immediately
        with st.chat_message("user"):
            st.markdown(user_input)
    
        chat_messages_str = json.dumps(chat_history)
        get_answer(chat_messages_str, selected_claim_context_str)
        
else: 
    if st.button("Go"):
        get_answer(chat_messages_str, selected_claim_context_str)

