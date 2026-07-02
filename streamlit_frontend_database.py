import uuid

import streamlit as st
from langchain_core.messages import HumanMessage

from langgraph_database_backend import chatbot, llm, retrieve_all_threads


# **************************************** utility functions **************************************
def generate_thread_id_and_chat_title():
    return {'thread_id': uuid.uuid4(), 'chat_title': 'New tab'}


def create_new_thread():
    thread = generate_thread_id_and_chat_title()
    st.session_state['chat_threads'].append(thread)
    st.session_state['current_thread_id'] = thread['thread_id']
    st.session_state['message_history'] = []
    return thread


def get_current_thread():
    thread_id = st.session_state['current_thread_id']
    for thread in st.session_state['chat_threads']:
        if thread['thread_id'] == thread_id:
            return thread
    return st.session_state['chat_threads'][0]


def load_conversation(thread_id):
    state = chatbot.get_state(config={'configurable': {'thread_id': thread_id}})
    return state.values.get('messages', [])


def get_thread_title(thread_id):
    messages = load_conversation(thread_id)
    if not messages:
        return 'New tab'

    first_user = next((msg.content for msg in messages if isinstance(msg, HumanMessage)), None)
    if first_user:
        return first_user if len(first_user) <= 30 else first_user[:27].rstrip() + '...'

    return 'Saved chat'


# **************************************** Session Setup **************************************
if 'chat_threads' not in st.session_state:
    persisted_threads = retrieve_all_threads()
    if persisted_threads:
        st.session_state['chat_threads'] = [
            {'thread_id': thread_id, 'chat_title': get_thread_title(thread_id)}
            for thread_id in persisted_threads
        ]
        st.session_state['current_thread_id'] = st.session_state['chat_threads'][0]['thread_id']
        st.session_state['message_history'] = [
            {'role': 'user' if isinstance(msg, HumanMessage) else 'assistant', 'content': msg.content}
            for msg in load_conversation(st.session_state['current_thread_id'])
        ]
    else:
        create_new_thread()

if 'current_thread_id' not in st.session_state:
    st.session_state['current_thread_id'] = st.session_state['chat_threads'][0]['thread_id']

if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []


# **************************************** Sidebar UI **************************************
st.sidebar.title('langgraph ChatBot')
if st.sidebar.button('New Chat', key='new_chat', use_container_width=True):
    create_new_thread()

st.sidebar.header('My Conversations')
for thread in st.session_state['chat_threads'][::-1]:
    if st.sidebar.button(thread['chat_title'], key=f"thread_{thread['thread_id']}", use_container_width=True):
        st.session_state['current_thread_id'] = thread['thread_id']
        st.session_state['message_history'] = [
            {'role': 'user' if isinstance(msg, HumanMessage) else 'assistant', 'content': msg.content}
            for msg in load_conversation(thread['thread_id'])
        ]
        for saved_thread in st.session_state['chat_threads']:
            if saved_thread['thread_id'] == thread['thread_id']:
                saved_thread['chat_title'] = get_thread_title(thread['thread_id'])
                break


# **************************************** Main UI **************************************
for message in st.session_state['message_history']:
    with st.chat_message(message['role']):
        st.text(message['content'])

user_input = st.chat_input('Type here')
if user_input:
    st.session_state['message_history'].append({'role': 'user', 'content': user_input})
    with st.chat_message('user'):
        st.text(user_input)

    current_thread = get_current_thread()
    human_messages = [msg['content'] for msg in st.session_state['message_history'] if msg['role'] == 'user']
    human_msg_count = len(human_messages)

    if human_msg_count == 1 and current_thread['chat_title'] == 'New tab':
        prompt = (
            'Create a short, memorable chat title from this single user message. '
            'The title should make it easy to remember what was discussed:\n\n'
            f'{human_messages[0]}'
        )
        current_thread['chat_title'] = llm.invoke(prompt).content
        st.session_state['chat_threads'] = st.session_state['chat_threads']

    elif human_msg_count == 4:
        human_text = ' '.join(human_messages)
        prompt = (
            'The user has now asked multiple questions. Create a better chat title that reflects the actual intent '
            'or goal of the conversation based on these user messages:\n\n'
            f'{human_text}'
        )
        current_thread['chat_title'] = llm.invoke(prompt).content
        st.session_state['chat_threads'] = st.session_state['chat_threads']

    CONFIG = {'configurable': {'thread_id': current_thread['thread_id']}}
    with st.chat_message('assistant'):
        ai_message = st.write_stream(
            message_chunk.content for message_chunk, metadata in chatbot.stream(
                {'messages': [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode='messages',
            )
        )
    st.session_state['message_history'].append({'role': 'assistant', 'content': ai_message})
    