import uuid

import streamlit as st
from langchain_core.messages import HumanMessage

from langgraph_backend import chatbot
from langgraph_backend import llm
import pdb;


# **************************************** utility functions **************************************
def generate_thread_id_and_chat_title():
    thread_id = uuid.uuid4()
    chat_title = "New tab"
    return {'thread_id':thread_id, "chat_title": chat_title}

def reset_chat():
    thread_id_and_chat_title = [generate_thread_id_and_chat_title()]
    st.session_state['thread_id_and_chat_title'] = thread_id_and_chat_title
    add_thread(st.session_state['thread_id_and_chat_title'][0])
    st.session_state['message_history'] = []

def add_thread(thread_id_and_chat_title):
    if thread_id_and_chat_title not in st.session_state['chat_threads']:
        st.session_state['chat_threads'].append(thread_id_and_chat_title)

def load_conversation(thread_id):
    state = chatbot.get_state(config={'configurable': {'thread_id': thread_id}})
    # Check if messages key exists in state values, return empty list if not
    return state.values.get('messages', [])

# **************************************** Session Setup **************************************
if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []

if 'thread_id_and_chat_title' not in st.session_state:
    st.session_state['thread_id_and_chat_title'] = [generate_thread_id_and_chat_title()]

if 'chat_threads' not in st.session_state:
    st.session_state['chat_threads'] = []

add_thread(st.session_state['thread_id_and_chat_title'][0])

# **************************************** Sidebar UI **************************************

st.sidebar.title('langgraph ChatBot')
if st.sidebar.button('New Chat'):
    reset_chat()
st.sidebar.header('My Conversations')

for item in st.session_state['chat_threads'][::-1]:
    if st.sidebar.button(str(item['chat_title']), key=f"thread_{item['thread_id']}"):
        st.session_state['thread_id_and_chat_title'] = [item]
        messages = load_conversation(item['thread_id'])

        temp_messages = []
        for msg in messages:
            if isinstance(msg, HumanMessage):
                role='user'
            else:
                role='assistant'
            temp_messages.append({'role':role, 'content': msg.content})
        st.session_state['message_history'] = temp_messages

# **************************************** Main UI **************************************

# load the conversation history 
for message in st.session_state['message_history']:
    with st.chat_message(message['role']):
        st.text(message['content'])

user_input = st.chat_input('Type here')

if user_input:
    # first add the message to message history 
    st.session_state['message_history'].append({'role': 'user', 'content':user_input})
    with st.chat_message('user'):
        st.text(user_input)

    current_thread = st.session_state['thread_id_and_chat_title'][0]
    user_messages = [msg['content'] for msg in st.session_state['message_history'] if msg['role'] == 'user']
    human_msg_count = len(user_messages)

    if human_msg_count == 1 and current_thread['chat_title'] == 'New tab':
        prompt = (
            'Create a short, memorable chat title from this single user message. '
            'The title should make it easy to remember what was discussed:\n\n'
            f'{user_messages[0]}'
        )
        chat_title = llm.invoke(prompt).content
        current_thread['chat_title'] = chat_title

    elif human_msg_count == 4:
        human_text = ' '.join(user_messages)
        prompt = (
            'The user has now asked multiple questions. Create a better chat title that reflects the actual intent '
            'or goal of the conversation based on these user messages:\n\n'
            f'{human_text}'
        )
        chat_title = llm.invoke(prompt).content
        current_thread['chat_title'] = chat_title

    for thread in st.session_state['chat_threads']:
        if thread['thread_id'] == current_thread['thread_id']:
            thread['chat_title'] = current_thread['chat_title']
            break

    st.session_state['chat_threads'] = st.session_state['chat_threads']
    st.session_state['thread_id_and_chat_title'] = [current_thread]

    CONFIG = {'configurable': {'thread_id': current_thread['thread_id']}}

    with st.chat_message('assistant'):
        ai_message = st.write_stream(
            message_chunk.content for message_chunk, metadata in chatbot.stream(
                {'messages': [HumanMessage(content=user_input)]},
                config= CONFIG,
                stream_mode = 'messages'
            )
        )
    # add the message to message history 
    st.session_state['message_history'].append({'role': 'assistant', 'content': ai_message})
    