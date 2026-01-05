/**
 * HEA Multi-Agent Property Prediction System
 * Frontend Application JavaScript
 */

// ============================================================================
// Configuration
// ============================================================================

const API_BASE = '';
const ELEMENTS = ['Cu', 'Fe', 'Ni', 'Cr', 'Co', 'Al', 'Ti', 'Mn', 'V', 'Zr'];

// ============================================================================
// State
// ============================================================================

const state = {
    composition: {},
    lastPrediction: null,
    chartInstance: null,
    wsConnection: null
};

// ============================================================================
// DOM Elements
// ============================================================================

const elements = {
    // Tabs
    navBtns: document.querySelectorAll('.nav-btn'),
    tabContents: document.querySelectorAll('.tab-content'),

    // Prediction
    formulaInput: document.getElementById('composition-formula'),
    slidersGrid: document.querySelector('.sliders-grid'),
    totalPercentage: document.getElementById('total-percentage'),
    predictBtn: document.getElementById('predict-btn'),
    resultsPlaceholder: document.getElementById('results-placeholder'),
    resultsContent: document.getElementById('results-content'),
    tsValue: document.getElementById('ts-value'),
    uncertainty: document.getElementById('uncertainty'),
    ciValue: document.getElementById('ci-value'),
    featuresGrid: document.getElementById('features-grid'),
    contributionsChart: document.getElementById('contributions-chart'),

    // Chat
    chatMessages: document.getElementById('chat-messages'),
    chatInput: document.getElementById('chat-input'),
    sendBtn: document.getElementById('send-btn'),
    clearChatBtn: document.getElementById('clear-chat-btn'),

    // Loading
    loadingOverlay: document.getElementById('loading-overlay'),

    // Examples
    exampleBtns: document.querySelectorAll('.example-btn')
};

// ============================================================================
// Tab Navigation
// ============================================================================

function initTabs() {
    elements.navBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            const tab = btn.dataset.tab;

            // Update nav buttons
            elements.navBtns.forEach(b => b.classList.remove('active'));
            btn.classList.add('active');

            // Update tab content
            elements.tabContents.forEach(content => {
                content.classList.remove('active');
                if (content.id === `${tab}-tab`) {
                    content.classList.add('active');
                }
            });
        });
    });
}

// ============================================================================
// Composition Sliders
// ============================================================================

function initSliders() {
    const grid = elements.slidersGrid;
    grid.innerHTML = '';

    ELEMENTS.forEach(element => {
        const sliderItem = document.createElement('div');
        sliderItem.className = 'slider-item';
        sliderItem.innerHTML = `
            <div class="slider-header">
                <span class="slider-label">${element}</span>
                <span class="slider-value" id="value-${element}">0%</span>
            </div>
            <input 
                type="range" 
                class="element-slider" 
                id="slider-${element}"
                min="0" 
                max="50" 
                value="0"
                data-element="${element}"
            >
        `;
        grid.appendChild(sliderItem);

        // Add event listener
        const slider = sliderItem.querySelector('.element-slider');
        slider.addEventListener('input', (e) => {
            updateSliderValue(element, parseInt(e.target.value));
        });
    });
}

function updateSliderValue(element, value) {
    state.composition[element] = value;
    document.getElementById(`value-${element}`).textContent = `${value}%`;
    updateTotalPercentage();
    updateFormulaFromSliders();
}

function updateTotalPercentage() {
    const total = Object.values(state.composition).reduce((sum, val) => sum + val, 0);
    elements.totalPercentage.textContent = `${total}%`;

    elements.totalPercentage.classList.remove('valid', 'invalid');
    if (total === 100) {
        elements.totalPercentage.classList.add('valid');
    } else if (total > 0) {
        elements.totalPercentage.classList.add('invalid');
    }
}

function updateFormulaFromSliders() {
    const parts = [];
    for (const [element, value] of Object.entries(state.composition)) {
        if (value > 0) {
            parts.push(`${element}${value}`);
        }
    }
    elements.formulaInput.value = parts.join('');
}

function updateSlidersFromFormula(formula) {
    // Reset all sliders
    ELEMENTS.forEach(el => {
        state.composition[el] = 0;
        document.getElementById(`slider-${el}`).value = 0;
        document.getElementById(`value-${el}`).textContent = '0%';
    });

    // Parse formula
    const pattern = /([A-Z][a-z]?)(\d*\.?\d*)/g;
    let match;
    const compositions = {};

    while ((match = pattern.exec(formula)) !== null) {
        const [, element, amount] = match;
        if (element && ELEMENTS.includes(element)) {
            compositions[element] = parseFloat(amount) || 20; // Default to 20 if no number
        }
    }

    // Update sliders
    for (const [element, value] of Object.entries(compositions)) {
        const intValue = Math.round(value);
        state.composition[element] = intValue;
        const slider = document.getElementById(`slider-${element}`);
        const valueLabel = document.getElementById(`value-${element}`);
        if (slider && valueLabel) {
            slider.value = intValue;
            valueLabel.textContent = `${intValue}%`;
        }
    }

    updateTotalPercentage();
}

// ============================================================================
// Prediction
// ============================================================================

async function predict() {
    const composition = elements.formulaInput.value.trim();

    if (!composition) {
        showMessage('Please enter a composition', 'error');
        return;
    }

    // Get selected processing method
    const processingMethod = document.querySelector('input[name="processing"]:checked')?.value || 'as_cast';

    showLoading(true);

    try {
        const response = await fetch(`${API_BASE}/api/predict`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                composition,
                processing_method: processingMethod
            })
        });

        const data = await response.json();

        if (data.success) {
            displayResults(data);
            state.lastPrediction = data;
        } else {
            showMessage(data.error || 'Prediction failed', 'error');
        }
    } catch (error) {
        console.error('Prediction error:', error);
        showMessage('Error connecting to server. Make sure the backend is running.', 'error');
    } finally {
        showLoading(false);
    }
}

function displayResults(data) {
    // Show results section
    elements.resultsPlaceholder.classList.add('hidden');
    elements.resultsContent.classList.remove('hidden');

    // Main values
    elements.tsValue.textContent = data.tensile_strength?.toFixed(1) || '---';
    elements.uncertainty.textContent = `±${data.uncertainty?.toFixed(1) || '--'} MPa`;

    if (data.confidence_interval) {
        elements.ciValue.textContent =
            `${data.confidence_interval[0]?.toFixed(1)} to ${data.confidence_interval[1]?.toFixed(1)} MPa`;
    }

    // Key features
    displayFeatures(data.key_features);

    // Model contributions chart
    if (data.model_contributions) {
        displayContributionsChart(data.model_contributions);
    }
}

function displayFeatures(features) {
    if (!features) return;

    const grid = elements.featuresGrid;
    grid.innerHTML = '';

    const featureLabels = {
        'VEC': 'VEC',
        'atomic_size_mismatch': 'δ (%)',
        'mixing_enthalpy': 'ΔHmix (kJ/mol)',
        'mixing_entropy': 'ΔSmix (J/mol·K)',
        'predicted_phase': 'Phase',
        'avg_melting_point_K': 'Tm (K)'
    };

    for (const [key, label] of Object.entries(featureLabels)) {
        if (features[key] !== undefined) {
            const item = document.createElement('div');
            item.className = 'feature-item';

            let value = features[key];
            if (typeof value === 'number') {
                value = value.toFixed(2);
            }

            item.innerHTML = `
                <span class="feature-name">${label}</span>
                <span class="feature-value">${value}</span>
            `;
            grid.appendChild(item);
        }
    }
}

function displayContributionsChart(contributions) {
    const ctx = elements.contributionsChart;

    // Destroy existing chart
    if (state.chartInstance) {
        state.chartInstance.destroy();
    }

    const labels = Object.keys(contributions);
    const values = Object.values(contributions);

    // Calculate colors based on values
    const avgValue = values.reduce((a, b) => a + b, 0) / values.length;
    const colors = values.map(v => {
        const diff = v - avgValue;
        if (Math.abs(diff) < avgValue * 0.05) {
            return 'rgba(102, 178, 178, 0.8)'; // Accent color
        } else if (diff > 0) {
            return 'rgba(102, 145, 230, 0.8)'; // Primary color (higher)
        } else {
            return 'rgba(150, 150, 150, 0.6)'; // Muted (lower)
        }
    });

    state.chartInstance = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: labels.map(l => l.replace('_', ' ')),
            datasets: [{
                label: 'Predicted Tensile Strength (MPa)',
                data: values,
                backgroundColor: colors,
                borderColor: colors.map(c => c.replace('0.8', '1').replace('0.6', '0.8')),
                borderWidth: 1,
                borderRadius: 6
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            plugins: {
                legend: {
                    display: false
                },
                tooltip: {
                    backgroundColor: 'rgba(20, 25, 35, 0.9)',
                    titleColor: '#fff',
                    bodyColor: '#aaa',
                    padding: 12,
                    cornerRadius: 8,
                    callbacks: {
                        label: (context) => `${context.parsed.y.toFixed(1)} MPa`
                    }
                }
            },
            scales: {
                y: {
                    beginAtZero: false,
                    grid: {
                        color: 'rgba(255, 255, 255, 0.05)'
                    },
                    ticks: {
                        color: '#888',
                        callback: (value) => `${value} MPa`
                    }
                },
                x: {
                    grid: {
                        display: false
                    },
                    ticks: {
                        color: '#888'
                    }
                }
            }
        }
    });
}

// ============================================================================
// Chat
// ============================================================================

async function sendChatMessage() {
    const message = elements.chatInput.value.trim();

    if (!message) return;

    // Add user message to chat
    addMessageToChat('user', message);
    elements.chatInput.value = '';

    // Show typing indicator
    const typingId = addTypingIndicator();

    try {
        const response = await fetch(`${API_BASE}/api/chat`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ message })
        });

        const data = await response.json();

        // Remove typing indicator
        removeTypingIndicator(typingId);

        // Add assistant response
        if (data.type === 'prediction') {
            // Format prediction response
            const pred = data.prediction;
            let responseText = `**Prediction Result**\n\n`;
            responseText += `Tensile Strength: **${pred.tensile_strength} MPa**\n`;
            responseText += `Uncertainty: ±${pred.uncertainty} MPa\n\n`;
            if (data.explanation) {
                responseText += data.explanation;
            }
            addMessageToChat('assistant', responseText);
        } else if (data.type === 'error') {
            addMessageToChat('assistant', `Error: ${data.error}\n\n${data.suggestion || ''}`);
        } else {
            addMessageToChat('assistant', data.response || 'No response');
        }

    } catch (error) {
        removeTypingIndicator(typingId);
        addMessageToChat('assistant', 'Error connecting to server. Please make sure the backend is running.');
    }
}

function addMessageToChat(role, content) {
    const messageDiv = document.createElement('div');
    messageDiv.className = `message ${role}`;

    const avatar = role === 'user' ? '👤' : '🤖';

    // Simple markdown-like parsing
    let htmlContent = content
        .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
        .replace(/\n/g, '<br>');

    messageDiv.innerHTML = `
        <div class="message-avatar">${avatar}</div>
        <div class="message-content">${htmlContent}</div>
    `;

    elements.chatMessages.appendChild(messageDiv);
    elements.chatMessages.scrollTop = elements.chatMessages.scrollHeight;
}

function addTypingIndicator() {
    const id = `typing-${Date.now()}`;
    const indicator = document.createElement('div');
    indicator.className = 'message assistant';
    indicator.id = id;
    indicator.innerHTML = `
        <div class="message-avatar">🤖</div>
        <div class="message-content">
            <em>Thinking...</em>
        </div>
    `;
    elements.chatMessages.appendChild(indicator);
    elements.chatMessages.scrollTop = elements.chatMessages.scrollHeight;
    return id;
}

function removeTypingIndicator(id) {
    const indicator = document.getElementById(id);
    if (indicator) {
        indicator.remove();
    }
}

async function clearChat() {
    try {
        await fetch(`${API_BASE}/api/clear`, { method: 'POST' });
    } catch (e) {
        console.warn('Could not clear server history');
    }

    // Clear UI
    elements.chatMessages.innerHTML = `
        <div class="message assistant">
            <div class="message-avatar">🤖</div>
            <div class="message-content">
                <p>Chat cleared. How can I help you with HEA property prediction?</p>
            </div>
        </div>
    `;
}

// ============================================================================
// Utilities
// ============================================================================

function showLoading(show) {
    if (show) {
        elements.loadingOverlay.classList.remove('hidden');
    } else {
        elements.loadingOverlay.classList.add('hidden');
    }
}

function showMessage(message, type = 'info') {
    // Simple alert for now - could be replaced with toast notifications
    alert(message);
}

// ============================================================================
// Event Listeners
// ============================================================================

function initEventListeners() {
    // Predict button
    elements.predictBtn.addEventListener('click', predict);

    // Formula input - update sliders on change
    elements.formulaInput.addEventListener('change', (e) => {
        updateSlidersFromFormula(e.target.value);
    });

    // Enter key on formula input
    elements.formulaInput.addEventListener('keypress', (e) => {
        if (e.key === 'Enter') {
            predict();
        }
    });

    // Example buttons
    elements.exampleBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            const formula = btn.dataset.formula;
            elements.formulaInput.value = formula;
            updateSlidersFromFormula(formula);
        });
    });

    // Chat send button
    elements.sendBtn.addEventListener('click', sendChatMessage);

    // Chat input enter key
    elements.chatInput.addEventListener('keypress', (e) => {
        if (e.key === 'Enter') {
            sendChatMessage();
        }
    });

    // Clear chat button
    elements.clearChatBtn.addEventListener('click', clearChat);
}

// ============================================================================
// Initialization
// ============================================================================

function init() {
    console.log('Initializing HEA Multi-Agent System UI...');

    initTabs();
    initSliders();
    initEventListeners();

    // Set default example
    const defaultFormula = 'Cu20Fe20Ni20Cr20Co20';
    elements.formulaInput.value = defaultFormula;
    updateSlidersFromFormula(defaultFormula);

    console.log('UI initialized successfully!');
}

// Run on DOM ready
document.addEventListener('DOMContentLoaded', init);
