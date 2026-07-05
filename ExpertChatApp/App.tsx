import React, { useState, useEffect } from 'react';
import Markdown from 'react-native-markdown-display';
import AsyncStorage from '@react-native-async-storage/async-storage';
import {
  SafeAreaView,
  View,
  TextInput,
  Text,
  TouchableOpacity,
  FlatList,
  StyleSheet,
  KeyboardAvoidingView,
  Platform,
  ActivityIndicator,
  ListRenderItem
} from 'react-native';

import SyntaxHighlighter from 'react-native-syntax-highlighter';
import { atomDark } from 'react-syntax-highlighter/dist/esm/styles/prism';

interface Message {
  id: string;
  text: string;
  sender: 'user' | 'ai';
}

const STORAGE_KEY = '@chat_history';
const DEFAULT_GREETING: Message = { 
  id: '1', 
  text: "Hello! I am your Local CS Expert. Ask me about anything related to computer science!", 
  sender: 'ai' 
};

export default function App() {
  const [inputText, setInputText] = useState('');
  const [messages, setMessages] = useState<Message[]>([DEFAULT_GREETING]);
  const [isLoading, setIsLoading] = useState(false);

  useEffect(() => {
    loadHistory();
  }, []);

  const loadHistory = async () => {
    try {
      const savedMessages = await AsyncStorage.getItem(STORAGE_KEY);
      if (savedMessages !== null) {
        setMessages(JSON.parse(savedMessages));
      }
    } catch (e) {
      console.error('Failed to load chat history', e);
    }
  };

  const saveHistory = async (newMessages: Message[]) => {
    try {
      await AsyncStorage.setItem(STORAGE_KEY, JSON.stringify(newMessages));
    } catch (e) {
      console.error('Failed to save chat history', e);
    }
  };

  const clearHistory = async () => {
    try {
      await AsyncStorage.removeItem(STORAGE_KEY);
      setMessages([DEFAULT_GREETING]); 
    } catch (e) {
      console.error('Failed to clear chat history', e);
    }
  };

  const sendMessage = async () => {
    if (!inputText.trim()) return;

    const userMessageText = inputText;
    setInputText(''); 
    
    const updatedWithUser: Message[] = [...messages, { id: Date.now().toString(), text: userMessageText, sender: 'user' }];
    setMessages(updatedWithUser);
    saveHistory(updatedWithUser); 
    
    setIsLoading(true);

    try {
      const response = await fetch('http://localhost:8000/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: userMessageText }),
      });

      const data = await response.json();
      let aiText = data.answer;
      
      if (data.sources && data.sources.length > 0) {
        aiText += '\n\nSources:\n' + data.sources.map((s: { book: string, page: string }) => `- ${s.book} (p. ${s.page})`).join('\n');
      }

      const updatedWithAI: Message[] = [...updatedWithUser, { id: Date.now().toString(), text: aiText, sender: 'ai' }];
      setMessages(updatedWithAI);
      saveHistory(updatedWithAI); 

    } catch (error) {
      console.error(error);
      const errorMsg: Message = { id: Date.now().toString(), text: "Error: Could not connect to the local AI engine. Is Uvicorn running?", sender: 'ai' };
      const updatedWithError = [...updatedWithUser, errorMsg];
      setMessages(updatedWithError);
      saveHistory(updatedWithError);
    } finally {
      setIsLoading(false);
    }
  };

  const markdownRules = {
    fence: (node: any, children: any, parent: any, styles: any) => {
      return (
        <View key={node.key} style={styles.codeBlockContainer}>
          <SyntaxHighlighter
            language={node.sourceInfo || 'javascript'}
            style={atomDark}
            highlighter="prism"
            customStyle={{ padding: 12, borderRadius: 8, marginVertical: 5 }}
          >
            {node.content}
          </SyntaxHighlighter>
        </View>
      );
    }
  };

  const renderMessage: ListRenderItem<Message> = ({ item }) => (
    <View style={[styles.messageBubble, item.sender === 'user' ? styles.userBubble : styles.aiBubble]}>
      <Markdown
        rules={markdownRules} 
        style={{
          body: { color: item.sender === 'user' ? '#ffffff' : '#000000', fontSize: 16, lineHeight: 22 },
          heading1: { color: item.sender === 'user' ? '#ffffff' : '#000000', fontSize: 26, fontWeight: 'bold', marginBottom: 10 },
          heading2: { color: item.sender === 'user' ? '#ffffff' : '#000000', fontSize: 22, fontWeight: 'bold', marginBottom: 8 },
          heading3: { color: item.sender === 'user' ? '#ffffff' : '#000000', fontSize: 18, fontWeight: 'bold', marginBottom: 6 },
          strong: { fontWeight: 'bold', color: item.sender === 'user' ? '#ffffff' : '#000000' },
          code_inline: {
            backgroundColor: item.sender === 'user' ? '#3d5877' : '#d8d8d8',
            paddingHorizontal: 4,
            paddingVertical: 2,
            borderRadius: 4,
            fontFamily: Platform.OS === 'ios' ? 'Menlo' : 'monospace',
          },
        }}
      >
        {item.text}
      </Markdown>
    </View>
  );

  return (
    <SafeAreaView style={styles.container}>
      <View style={styles.header}>
        <View style={styles.headerSpacer} /> 
        <Text style={styles.headerTitle}>CS Expert Qwen</Text>
        <TouchableOpacity onPress={clearHistory} style={styles.clearButton}>
          <Text style={styles.clearButtonText}>Clear</Text>
        </TouchableOpacity>
      </View>

      <FlatList
        data={messages}
        keyExtractor={item => item.id}
        renderItem={renderMessage}
        contentContainerStyle={styles.chatContainer}
      />

      <KeyboardAvoidingView 
        behavior={Platform.OS === 'ios' ? 'padding' : 'height'}
        style={styles.inputContainer}
      >
        <TextInput
          style={styles.input}
          placeholder="ask anything related to cs"
          placeholderTextColor="#888"
          value={inputText}
          onChangeText={setInputText}
          onSubmitEditing={sendMessage}
        />
        <TouchableOpacity style={styles.sendButton} onPress={sendMessage} disabled={isLoading}>
          {isLoading ? (
            <ActivityIndicator color="#fff" />
          ) : (
            <Text style={styles.sendButtonText}>Send</Text>
          )}
        </TouchableOpacity>
      </KeyboardAvoidingView>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: '#f4f4f9' },
  header: { 
    padding: 15, 
    backgroundColor: '#ffffff', 
    borderBottomWidth: 1, 
    borderColor: '#e0e0e0', 
    flexDirection: 'row', 
    alignItems: 'center',
    justifyContent: 'space-between' 
  },
  headerSpacer: { width: 45 }, 
  headerTitle: { fontSize: 18, fontWeight: 'bold', color: '#333' },
  clearButton: { padding: 5 },
  clearButtonText: { color: '#ff4444', fontSize: 14, fontWeight: '600' },
  chatContainer: { padding: 15, paddingBottom: 20 },
  messageBubble: { maxWidth: '85%', padding: 12, borderRadius: 15, marginBottom: 10 }, 
  userBubble: { alignSelf: 'flex-end', backgroundColor: '#4b6785', borderBottomRightRadius: 2 },
  aiBubble: { alignSelf: 'flex-start', backgroundColor: '#e5e5ea', borderBottomLeftRadius: 2 },
  inputContainer: { flexDirection: 'row', padding: 10, backgroundColor: '#ffffff', borderTopWidth: 1, borderColor: '#e0e0e0' },
  input: { flex: 1, backgroundColor: '#f0f0f0', borderRadius: 20, paddingHorizontal: 15, fontSize: 16, color: '#333', marginRight: 10 },
  sendButton: { backgroundColor: '#0c243f', borderRadius: 20, paddingHorizontal: 20, justifyContent: 'center', alignItems: 'center' },
  sendButtonText: { color: '#ffffff', fontSize: 16, fontWeight: 'bold' }
});