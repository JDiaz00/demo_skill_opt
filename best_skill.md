# How to Create Agents in Microsoft Copilot Studio

## Overview
Microsoft Copilot Studio lets you create AI-powered agents (formerly chatbots) that can interact with users through natural language conversations.

## Steps to Create an Agent

### 1. Access Copilot Studio
- Go to https://copilotstudio.microsoft.com
- Sign in with your Microsoft 365 account
- Select the appropriate environment

### 2. Create a New Agent
- Click "Create" from the left navigation
- Choose "New agent" 
- Provide a name and description for your agent
- Select the primary language

### 3. Configure Topics
Topics define conversation flows. Each topic has:
- **Trigger phrases**: Words or sentences that activate the topic
- **Conversation nodes**: The flow of messages, questions, and actions
- **Variables**: Store user responses for later use

To create a topic:
1. Go to Topics tab
2. Click "New topic" > "From blank"
3. Add trigger phrases
4. Build the conversation flow using the visual editor

### 4. Add Actions
Actions let your agent perform tasks:
- Call Power Automate flows
- Query data from Dataverse
- Call external APIs using connectors

### 5. Test Your Agent
- Use the "Test your agent" panel
- Try different conversation paths
- Verify variable values are captured correctly

### 6. Publish
- Click "Publish" to make your agent available
- Deploy to channels: Teams, website, Facebook, etc.
