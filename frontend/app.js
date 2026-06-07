// API Base URL (relative path since served from the same FastAPI instance)
const API_BASE = '';

// DOM Elements
const apiStatusEl = document.getElementById('api-status');
const btnScrape = document.getElementById('btn-scrape');
const btnRetrain = document.getElementById('btn-retrain');
const scrapeIcon = document.getElementById('scrape-icon');
const retrainIcon = document.getElementById('retrain-icon');
const latestRateVal = document.getElementById('latest-rate-val');
const latestRateDate = document.getElementById('latest-rate-date');
const bestModelBadge = document.getElementById('best-model-badge');
const metricsTbody = document.getElementById('metrics-tbody');
const tabButtons = document.querySelectorAll('.tab-btn');
const tabContents = document.querySelectorAll('.tab-content');

// Images
const imgComparison = document.getElementById('img-comparison');
const imgFoldErrors = document.getElementById('img-fold-errors');
const imgHistogram = document.getElementById('img-histogram');

// Chatbot Elements
const chatbotWidget = document.getElementById('chatbot-widget');
const chatbotToggle = document.getElementById('chatbot-toggle');
const chatWindow = document.getElementById('chat-window');
const chatClose = document.getElementById('chat-close');
const chatMessages = document.getElementById('chat-messages');
const chatInput = document.getElementById('chat-input');
const chatSend = document.getElementById('chat-send');

// Toast Notification System
function showToast(message, type = 'info') {
    const container = document.getElementById('toast-container');
    const toast = document.createElement('div');
    toast.className = `toast ${type}`;
    
    let icon = 'fa-info-circle';
    if (type === 'success') icon = 'fa-check-circle';
    if (type === 'error') icon = 'fa-exclamation-circle';
    
    toast.innerHTML = `
        <i class="fa-solid ${icon}"></i>
        <span>${message}</span>
    `;
    
    container.appendChild(toast);
    
    // Trigger animation
    setTimeout(() => toast.classList.add('show'), 10);
    
    // Auto-remove after 4 seconds
    setTimeout(() => {
        toast.classList.remove('show');
        setTimeout(() => toast.remove(), 400);
    }, 4000);
}

// Check API Health
async function checkHealth() {
    try {
        const response = await fetch(`${API_BASE}/health`);
        const data = await response.json();
        if (data.status === 'ok') {
            apiStatusEl.innerHTML = '<span class="pulse-dot"></span> API Online';
            apiStatusEl.style.color = '#10b981';
            apiStatusEl.style.background = 'rgba(16, 185, 129, 0.1)';
            apiStatusEl.style.borderColor = 'rgba(16, 185, 129, 0.2)';
            return true;
        }
    } catch (error) {
        apiStatusEl.innerHTML = '<span class="pulse-dot" style="background-color: #ef4444; box-shadow: none;"></span> API Offline';
        apiStatusEl.style.color = '#ef4444';
        apiStatusEl.style.background = 'rgba(239, 68, 68, 0.1)';
        apiStatusEl.style.borderColor = 'rgba(239, 68, 68, 0.2)';
        return false;
    }
}

// Fetch rates, latest forecast, and runs
async function updateDashboard() {
    try {
        // 1. Fetch historical rates (for summary and chart)
        const ratesRes = await fetch(`${API_BASE}/api/rates?limit=100`);
        const rates = await ratesRes.json();
        
        if (rates && rates.length > 0) {
            latestRateVal.innerText = rates[0].valoare.toFixed(4);
            latestRateDate.innerText = rates[0].data;
        }

        // 2. Fetch latest runs info (metrics & plots)
        const runsRes = await fetch(`${API_BASE}/api/runs?limit=1`);
        const runsData = await runsRes.json();
        
        let bestModel = 'arima';
        let evalResults = {};
        let backtestData = null;
        
        if (runsData && runsData.runs && runsData.runs.length > 0) {
            const lastRun = runsData.runs[0];
            bestModel = lastRun.best_model;
            evalResults = lastRun.evaluation_results || {};
            backtestData = lastRun.heldout_backtest || null;
            
            // Set Best Model Badge
            bestModelBadge.innerText = bestModel.toUpperCase();
            
            // Fill Metrics Table
            metricsTbody.innerHTML = '';
            for (const [modelName, metrics] of Object.entries(evalResults)) {
                const isWinner = modelName === bestModel;
                const tr = document.createElement('tr');
                if (isWinner) tr.className = 'winner';
                
                tr.innerHTML = `
                    <td>${modelName.toUpperCase()} ${isWinner ? '<i class="fa-solid fa-crown" style="color: #f59e0b"></i>' : ''}</td>
                    <td>${metrics.mae.toFixed(5)}</td>
                    <td>${metrics.rmse.toFixed(5)}</td>
                    <td>${metrics.mape.toFixed(2)}%</td>
                `;
                metricsTbody.appendChild(tr);
            }
            
            // Refresh Diagnostic Plots (force reload cache using query param)
            const cacheBuster = `?t=${new Date().getTime()}`;
            imgComparison.src = `/backend/models/plots/model_comparison.png${cacheBuster}`;
            imgFoldErrors.src = `/backend/models/plots/fold_errors.png${cacheBuster}`;
            imgHistogram.src = `/backend/models/plots/error_histogram.png${cacheBuster}`;
        }

        // 3. Fetch latest forecast
        let forecastData = null;
        try {
            const forecastRes = await fetch(`${API_BASE}/api/forecast/latest`);
            if (forecastRes.status === 200) {
                forecastData = await forecastRes.json();
            }
        } catch (fError) {
            console.log("No latest forecast yet:", fError);
        }

        // 4. Render Interactive Chart
        renderChart(rates, forecastData, backtestData);
        
    } catch (error) {
        console.error("Error updating dashboard:", error);
        showToast("Eroare la actualizarea panoului principal", "error");
    }
}

// Render Plotly Chart
function renderChart(historicalRates, forecastData, backtestData) {
    const chartDiv = document.getElementById('plotly-chart');
    
    if (!historicalRates || historicalRates.length === 0) {
        chartDiv.innerHTML = '<div class="text-center" style="padding: 2rem; color: var(--text-secondary);">Nu există date istorice.</div>';
        return;
    }
    
    // Format historical rates (limit to last 44 business days ~ 2 months)
    const historySlice = historicalRates.slice(0, 44).reverse();
    const histDates = historySlice.map(r => r.data);
    const histValues = historySlice.map(r => r.valoare);
    
    // Traces array
    const traces = [];
    
    // Trace 1: Historical Real Rates
    traces.push({
        x: histDates,
        y: histValues,
        type: 'scatter',
        mode: 'lines+markers',
        name: 'Curs Real',
        line: { color: '#3b82f6', width: 3 },
        marker: { size: 6, color: '#1d4ed8' }
    });
    
    // Trace 2: Backtest predictions (last 14 days)
    if (backtestData && backtestData.predictions && backtestData.predictions.predicted && backtestData.predictions.predicted.length > 0) {
        const backtestDates = backtestData.predictions.dates;
        const backtestValues = backtestData.predictions.predicted;
        const backtestLower = backtestData.predictions.lower_95;
        const backtestUpper = backtestData.predictions.upper_95;
        const backtestModel = backtestData.predictions.model_name || 'Model';
        
        // Detailed hover texts: actuals, predicted, and errors
        const hoverTexts = backtestValues.map((predVal, idx) => {
            const actualVal = backtestData.predictions.actuals[idx];
            const error = actualVal - predVal;
            return `Data: ${backtestDates[idx]}<br>Predicție (${backtestModel.toUpperCase()}): ${predVal.toFixed(4)}<br>Curs Real: ${actualVal.toFixed(4)}<br>Eroare: ${error.toFixed(4)}`;
        });

        // 95% Confidence Interval for Backtest (shaded area)
        if (backtestLower && backtestUpper && backtestLower.length > 0) {
            // Draw Upper boundary
            traces.push({
                x: backtestDates,
                y: backtestUpper,
                type: 'scatter',
                mode: 'lines',
                line: { width: 0 },
                showlegend: false,
                hoverinfo: 'none'
            });
            
            // Draw Lower boundary and fill
            traces.push({
                x: backtestDates,
                y: backtestLower,
                type: 'scatter',
                mode: 'lines',
                line: { width: 0 },
                fill: 'tonexty',
                fillcolor: 'rgba(245, 158, 11, 0.08)',
                name: '95% Interval Backtest',
                showlegend: true,
                hoverinfo: 'none'
            });
        }

        traces.push({
            x: backtestDates,
            y: backtestValues,
            type: 'scatter',
            mode: 'lines+markers',
            name: `Backtest (${backtestModel.toUpperCase()})`,
            line: { color: '#f59e0b', width: 2, dash: 'dash' },
            marker: { size: 5, color: '#d97706' },
            text: hoverTexts,
            hoverinfo: 'text'
        });
    } else if (histDates.length >= 15) {
        // Fallback to naive shift if no model predictions are available
        const backtestDates = histDates.slice(-14);
        const backtestValues = histValues.slice(-15, -1);
        
        traces.push({
            x: backtestDates,
            y: backtestValues,
            type: 'scatter',
            mode: 'lines',
            name: 'Backtest (Z+1 Naiv)',
            line: { color: '#f59e0b', width: 2, dash: 'dash' }
        });
    }
    
    // Trace 3 & 4: Forecast and Confidence Intervals
    if (forecastData && forecastData.forecast && forecastData.forecast.length > 0) {
        const forecastPoints = forecastData.forecast;
        const forecastDates = forecastPoints.map(p => p.date);
        const forecastValues = forecastPoints.map(p => p.value);
        const lower95 = forecastPoints.map(p => p.lower_95);
        const upper95 = forecastPoints.map(p => p.upper_95);
        
        // Add last historical point to forecast start for continuous line drawing
        const lastHistDate = histDates[histDates.length - 1];
        const lastHistVal = histValues[histValues.length - 1];
        
        const fDates = [lastHistDate, ...forecastDates];
        const fValues = [lastHistVal, ...forecastValues];
        const fLower = [lastHistVal, ...lower95];
        const fUpper = [lastHistVal, ...upper95];
        
        // Trace 3: Confidence Interval Shaded Area
        // Draw Upper boundary
        traces.push({
            x: fDates,
            y: fUpper,
            type: 'scatter',
            mode: 'lines',
            line: { width: 0 },
            showlegend: false,
            hoverinfo: 'none'
        });
        
        // Draw Lower boundary and fill in between
        traces.push({
            x: fDates,
            y: fLower,
            type: 'scatter',
            mode: 'lines',
            line: { width: 0 },
            fill: 'tonexty',
            fillcolor: 'rgba(16, 185, 129, 0.12)',
            name: '95% Interval Predicție',
            showlegend: true,
            hoverinfo: 'none'
        });
        
        // Trace 4: Forecast Mean Line
        traces.push({
            x: fDates,
            y: fValues,
            type: 'scatter',
            mode: 'lines+markers',
            name: 'Prognoză',
            line: { color: '#10b981', width: 3 },
            marker: { size: 6, color: '#047857' }
        });
    }
    
    // Plotly layout configuration
    const layout = {
        paper_bgcolor: 'rgba(0,0,0,0)',
        plot_bgcolor: 'rgba(0,0,0,0)',
        margin: { l: 40, r: 20, t: 10, b: 30 },
        xaxis: {
            gridcolor: 'rgba(255, 255, 255, 0.05)',
            tickcolor: 'rgba(255, 255, 255, 0.1)',
            tickfont: { color: 'var(--text-secondary)' },
            type: 'date'
        },
        yaxis: {
            gridcolor: 'rgba(255, 255, 255, 0.05)',
            tickcolor: 'rgba(255, 255, 255, 0.1)',
            tickfont: { color: 'var(--text-secondary)' },
            title: { text: 'Valoare MDL/RON', font: { color: 'var(--text-secondary)', size: 12 } }
        },
        showlegend: false,
        hovermode: 'x unified'
    };
    
    const config = { responsive: true, displayModeBar: false };
    
    // Clear loader and render plot
    chartDiv.innerHTML = '';
    Plotly.newPlot(chartDiv, traces, layout, config);
}

// Scrape Handler
btnScrape.addEventListener('click', async () => {
    btnScrape.disabled = true;
    scrapeIcon.classList.add('fa-spin', 'spin');
    showToast("Scraping declanșat pentru cursurile BNR...", "info");
    
    try {
        const response = await fetch(`${API_BASE}/api/scrape`, { method: 'POST' });
        const data = await response.json();
        
        if (response.status === 200 && data.status === 'success') {
            showToast("Datele au fost actualizate cu succes!", "success");
            await updateDashboard();
        } else {
            showToast("Scraping-ul a eșuat.", "error");
        }
    } catch (error) {
        showToast("Eroare de conexiune la declanșarea scraping-ului.", "error");
    } finally {
        btnScrape.disabled = false;
        scrapeIcon.classList.remove('fa-spin', 'spin');
    }
});

// Retrain Handler
btnRetrain.addEventListener('click', async () => {
    btnRetrain.disabled = true;
    retrainIcon.classList.add('fa-spin', 'spin');
    showToast("Reantrenarea modelelor a început. Grid Search în desfășurare...", "info");
    
    try {
        const response = await fetch(`${API_BASE}/api/retrain`, { method: 'POST' });
        const data = await response.json();
        
        if (response.status === 200 && data.status === 'success') {
            showToast(`Reantrenare finalizată! Model optim: ${data.best_model.toUpperCase()}`, "success");
            await updateDashboard();
        } else {
            showToast("Reantrenarea a eșuat.", "error");
        }
    } catch (error) {
        showToast("Eroare de conexiune la declanșarea reantrenării.", "error");
    } finally {
        btnRetrain.disabled = false;
        retrainIcon.classList.remove('fa-spin', 'spin');
    }
});

// Diagnostic Tabs switching
tabButtons.forEach(btn => {
    btn.addEventListener('click', () => {
        tabButtons.forEach(b => b.classList.remove('active'));
        tabContents.forEach(c => c.classList.remove('active'));
        
        btn.classList.add('active');
        const tabId = btn.getAttribute('data-tab');
        document.getElementById(tabId).classList.add('active');
    });
});

// ============================================================
// CHATBOT WIDGET LOGIC
// ============================================================
let chatHistory = [];

// Open/Close Chat window
chatbotToggle.addEventListener('click', () => {
    chatWindow.classList.toggle('open');
});

chatClose.addEventListener('click', () => {
    chatWindow.classList.remove('open');
});

// Append chat message to container
function appendMessage(sender, text) {
    const msgDiv = document.createElement('div');
    msgDiv.className = `message ${sender}`;
    
    // Parse bold text and bullet points safely
    let formattedText = text
        .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
        .replace(/\n- (.*?)/g, '<br>• $1')
        .replace(/\n\* (.*?)/g, '<br>• $1')
        .replace(/\n\d+\.\s(.*?)/g, (match, p1, offset, string) => `<br>${match.trim()}`);
    
    msgDiv.innerHTML = formattedText;
    chatMessages.appendChild(msgDiv);
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

// Show/Hide Typing Indicator
function showTypingIndicator() {
    const indDiv = document.createElement('div');
    indDiv.className = 'message assistant typing-indicator';
    indDiv.id = 'typing-indicator';
    indDiv.innerHTML = `
        <span class="typing-dot"></span>
        <span class="typing-dot"></span>
        <span class="typing-dot"></span>
    `;
    chatMessages.appendChild(indDiv);
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

function removeTypingIndicator() {
    const indicator = document.getElementById('typing-indicator');
    if (indicator) indicator.remove();
}

// Execute Tool Calls requested by LLM
async function executeTool(toolCall) {
    const functionName = toolCall.function;
    const params = toolCall.parameters || {};
    
    showToast(`Chatbot activează tool-ul: ${functionName}`, 'info');
    
    let result = null;
    try {
        if (functionName === 'get_latest_exchange_rate') {
            const res = await fetch(`${API_BASE}/api/rates?limit=5`);
            result = await res.json();
        } 
        else if (functionName === 'get_forecast_summary') {
            const res = await fetch(`${API_BASE}/api/forecast/latest`);
            result = await res.json();
        } 
        else if (functionName === 'get_model_metrics') {
            const res = await fetch(`${API_BASE}/api/runs?limit=1`);
            result = await res.json();
        } 
        else if (functionName === 'trigger_scrape') {
            const res = await fetch(`${API_BASE}/api/scrape`, { method: 'POST' });
            result = await res.json();
            // Automatically refresh dashboard if scrape happened
            await updateDashboard();
        } 
        else {
            result = { error: `Tool ${functionName} not found` };
        }
    } catch (e) {
        console.error("Tool execution failed", e);
        result = { error: `Connection error executing ${functionName}` };
    }
    
    return result;
}

// Main Send Handler
async function sendMessage() {
    const text = chatInput.value.trim();
    if (!text) return;
    
    appendMessage('user', text);
    chatInput.value = '';
    
    // Add user message to history
    chatHistory.push({ role: 'user', content: text });
    
    showTypingIndicator();
    
    try {
        // Send to backend chatbot API
        const response = await fetch(`${API_BASE}/api/chatbot/query`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ message: text, history: chatHistory })
        });
        
        const data = await response.json();
        removeTypingIndicator();
        
        if (response.status === 200) {
            let chatbotResponseText = data.response;
            
            // Check if chatbot returned a tool call request
            if (data.is_tool_call) {
                const toolCall = JSON.parse(chatbotResponseText);
                
                // Show typing indicator during tool call
                showTypingIndicator();
                
                // Execute backend tool call
                const toolResult = await executeTool(toolCall);
                
                removeTypingIndicator();
                showToast(`Tool ${toolCall.function} executat!`, 'success');
                
                // Re-send result to chatbot to formulate final natural response
                showTypingIndicator();
                
                const finalResponse = await fetch(`${API_BASE}/api/chatbot/query`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        message: `TOOL_RESULT: ${toolCall.function} -> ${JSON.stringify(toolResult)}`,
                        history: chatHistory
                    })
                });
                
                const finalData = await finalResponse.json();
                removeTypingIndicator();
                
                if (finalResponse.status === 200) {
                    appendMessage('assistant', finalData.response);
                    chatHistory.push({ role: 'assistant', content: finalData.response });
                } else {
                    appendMessage('assistant', "Am rulat funcția dar am întâmpinat o problemă la formatarea răspunsului.");
                }
            } else {
                // Regular natural response
                appendMessage('assistant', chatbotResponseText);
                chatHistory.push({ role: 'assistant', content: chatbotResponseText });
            }
            
        } else {
            appendMessage('assistant', "Scuzați-mă, întâmpin dificultăți de comunicare cu serverul.");
        }
    } catch (error) {
        removeTypingIndicator();
        console.error("Chat error:", error);
        appendMessage('assistant', "Eroare la trimiterea mesajului. Verificați conexiunea cu serverul backend.");
    }
}

// Chat input listeners
chatSend.addEventListener('click', sendMessage);
chatInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') sendMessage();
});

// ============================================================
// INITIALIZATION
// ============================================================
async function init() {
    const isOnline = await checkHealth();
    if (isOnline) {
        await updateDashboard();
        // Setup simple health polling every 10 seconds
        setInterval(checkHealth, 10000);
    }
}

// Start app
window.addEventListener('DOMContentLoaded', init);
