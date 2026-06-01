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

Include specific examples of effective trigger phrases for common scenarios.

For example, use phrases like 'I need help with my leave request' or 'What are the company policies on remote work?' to activate relevant topics.

To create a topic:
1. Go to Topics tab
2. Click "New topic" > "From blank"
3. Add trigger phrases
4. Build the conversation flow using the visual editor

Provide detailed guidance on constructing conversation flows, including tips for managing user responses and transitions.

### 4. Add Actions
Actions let your agent perform tasks:
- Call Power Automate flows
- Query data from Dataverse
- Call external APIs using connectors

- Provide detailed instructions on how to configure Power Automate flows and connect external APIs effectively.

### 5. Test Your Agent
- Use the "Test your agent" panel
- Try different conversation paths
- Verify variable values are captured correctly

Establish metrics for evaluating the agent's performance, such as response time, user satisfaction ratings, and completion rates for conversation paths.

### 6. Publish
- Click "Publish" to make your agent available
- Deploy to channels: Teams, website, Facebook, etc.
