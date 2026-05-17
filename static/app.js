document.addEventListener('DOMContentLoaded', () => {
    // 1. Initialize Lucide Icons
    lucide.createIcons();

    // 2. DOM Elements
    const sizeRange = document.getElementById('size_sqm');
    const sizeNumber = document.getElementById('size_sqm_num');
    const sizeDisplay = document.getElementById('size-val-display');
    const paymentMethod = document.getElementById('payment_method');
    const downPaymentGroup = document.getElementById('down-payment-group');
    const descriptionText = document.getElementById('description');
    
    // NLP Tags
    const tagFinished = document.getElementById('tag-finished');
    const tagPool = document.getElementById('tag-pool');
    const tagSea = document.getElementById('tag-sea');

    // Form and Outputs
    const form = document.getElementById('valuation-form');
    const loadingOverlay = document.getElementById('loading-overlay');
    const predictionOutput = document.getElementById('prediction-output');
    const predictedPriceEl = document.getElementById('predicted-price');
    const predictedPriceSqmEl = document.getElementById('predicted-price-sqm');
    const comparisonTextEl = document.getElementById('comparison-text');

    // Live Metrics
    const metricTotal = document.getElementById('stat-total');
    const metricAvgPrice = document.getElementById('stat-avg-price');
    const metricAvgSize = document.getElementById('stat-avg-size');
    const metricAvgSqmPrice = document.getElementById('stat-avg-sqm-price');

    let regionalStats = []; // to hold loaded regional average prices

    // 3. Synchronize Size Range & Number Inputs
    function updateSizeDisplay(val) {
        sizeRange.value = val;
        sizeNumber.value = val;
        sizeDisplay.textContent = `${val} sqm`;
    }

    sizeRange.addEventListener('input', (e) => {
        updateSizeDisplay(e.target.value);
    });

    sizeNumber.addEventListener('input', (e) => {
        let val = parseInt(e.target.value);
        if (isNaN(val)) val = 30;
        if (val < 30) val = 30;
        if (val > 1000) val = 1000;
        updateSizeDisplay(val);
    });

    // 4. Toggle Down Payment Input Based on Payment Method
    function toggleDownPayment() {
        if (paymentMethod.value === 'Installments') {
            downPaymentGroup.style.display = 'flex';
        } else {
            downPaymentGroup.style.display = 'none';
            document.getElementById('down_payment').value = 0;
        }
    }
    paymentMethod.addEventListener('change', toggleDownPayment);
    toggleDownPayment(); // run initially

    // 5. Real-Time NLP Tag Highlighting
    function analyzeDescriptionText() {
        const text = descriptionText.value.toLowerCase();
        
        // Check for Finished
        if (text.includes('finish') || text.includes('lux') || text.includes('تشطيب') || text.includes('مجهز')) {
            tagFinished.classList.add('active');
        } else {
            tagFinished.classList.remove('active');
        }
        
        // Check for Pool
        if (text.includes('pool') || text.includes('حمام سباحة') || text.includes('مسبح')) {
            tagPool.classList.add('active');
        } else {
            tagPool.classList.remove('active');
        }
        
        // Check for Sea View
        if (text.includes('sea view') || text.includes('bahr') || text.includes('بحر') || text.includes('رؤية')) {
            tagSea.classList.add('active');
        } else {
            tagSea.classList.remove('active');
        }
    }

    descriptionText.addEventListener('input', analyzeDescriptionText);
    analyzeDescriptionText(); // run initially

    // 6. Fetch live statistics & build charts
    fetch('/api/stats')
        .then(res => res.json())
        .then(data => {
            if (data.error) {
                console.error("API error:", data.error);
                return;
            }
            
            regionalStats = data.regions;

            // Populate dashboard metrics
            metricTotal.textContent = data.summary.total_listings.toLocaleString();
            metricAvgPrice.textContent = `${Math.round(data.summary.avg_price / 1e6 * 10) / 10}M EGP`;
            metricAvgSize.textContent = `${Math.round(data.summary.avg_size)} sqm`;
            metricAvgSqmPrice.textContent = `${Math.round(data.summary.avg_price_sqm).toLocaleString()} EGP`;

            // Draw Charts
            drawRegionChart(data.regions);
            drawDistributionChart(data.price_distribution);
        })
        .catch(err => console.error("Error fetching stats:", err));

    // 7. Chart Rendering Helper Functions
    function drawRegionChart(regions) {
        const ctx = document.getElementById('regionChart').getContext('2d');
        
        const labels = regions.map(r => r.region);
        const prices = regions.map(r => r.avg_price_sqm);
        
        // Create subtle gradient
        const gradient = ctx.createLinearGradient(0, 0, 400, 0);
        gradient.addColorStop(0, '#06b6d4'); // Teal
        gradient.addColorStop(1, '#6366f1'); // Indigo

        new Chart(ctx, {
            type: 'bar',
            data: {
                labels: labels,
                datasets: [{
                    label: 'Avg Price per sqm (EGP)',
                    data: prices,
                    backgroundColor: gradient,
                    borderColor: 'rgba(255, 255, 255, 0.05)',
                    borderWidth: 1,
                    borderRadius: 4,
                    barThickness: 16
                }]
            },
            options: {
                indexAxis: 'y',
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { display: false },
                    tooltip: {
                        backgroundColor: '#04060c',
                        titleColor: '#f8fafc',
                        bodyColor: '#94a3b8',
                        borderColor: 'rgba(255, 255, 255, 0.1)',
                        borderWidth: 1,
                        padding: 10,
                        callbacks: {
                            label: function(context) {
                                return `Price: ${Math.round(context.raw).toLocaleString()} EGP/sqm`;
                            }
                        }
                    }
                },
                scales: {
                    x: {
                        grid: { color: 'rgba(255, 255, 255, 0.03)' },
                        ticks: { color: '#64748b', font: { family: 'Outfit', size: 10 } }
                    },
                    y: {
                        grid: { display: false },
                        ticks: { color: '#94a3b8', font: { family: 'Outfit', size: 11 } }
                    }
                }
            }
        });
    }

    function drawDistributionChart(dist) {
        const ctx = document.getElementById('distributionChart').getContext('2d');
        
        const labels = dist.map(d => d.label);
        const counts = dist.map(d => d.count);

        new Chart(ctx, {
            type: 'line',
            data: {
                labels: labels,
                datasets: [{
                    label: 'Listings Count',
                    data: counts,
                    fill: true,
                    backgroundColor: 'rgba(16, 185, 129, 0.1)',
                    borderColor: '#10b981',
                    borderWidth: 2,
                    tension: 0.4,
                    pointBackgroundColor: '#10b981',
                    pointBorderColor: '#070a13',
                    pointBorderWidth: 2,
                    pointRadius: 4
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { display: false },
                    tooltip: {
                        backgroundColor: '#04060c',
                        titleColor: '#f8fafc',
                        bodyColor: '#94a3b8',
                        borderColor: 'rgba(255, 255, 255, 0.1)',
                        borderWidth: 1,
                        padding: 10
                    }
                },
                scales: {
                    x: {
                        grid: { display: false },
                        ticks: { color: '#94a3b8', font: { family: 'Outfit', size: 11 } }
                    },
                    y: {
                        grid: { color: 'rgba(255, 255, 255, 0.03)' },
                        ticks: { color: '#64748b', font: { family: 'Outfit', size: 10 } }
                    }
                }
            }
        });
    }

    // 8. Form Submission & Number Ticker Animation
    form.addEventListener('submit', (e) => {
        e.preventDefault();
        
        // Show loading state
        loadingOverlay.classList.add('active');
        predictionOutput.style.display = 'none';

        // Extract values
        const size_sqm = parseFloat(document.getElementById('size_sqm').value);
        const bedrooms = parseInt(document.getElementById('bedrooms').value);
        const bathrooms = parseInt(document.getElementById('bathrooms').value);
        const has_maid_room = document.getElementById('has_maid_room').checked ? 1 : 0;
        const region = document.getElementById('region').value;
        const city = document.getElementById('city').value;
        const compound = document.getElementById('compound').value;
        const type = document.getElementById('type').value;
        const payment_method = document.getElementById('payment_method').value;
        const down_payment = parseFloat(document.getElementById('down_payment').value || 0);
        const description = document.getElementById('description').value;

        const payload = {
            size_sqm,
            bedrooms,
            bathrooms,
            has_maid_room,
            region,
            city,
            compound,
            type,
            payment_method,
            down_payment,
            description
        };

        // Post request to prediction endpoint
        fetch('/api/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        })
        .then(res => res.json())
        .then(resData => {
            // Simulated delay for premium analytical feel
            setTimeout(() => {
                loadingOverlay.classList.remove('active');
                
                if (!resData.success) {
                    alert(`Valuation failed: ${resData.error}`);
                    return;
                }

                predictionOutput.style.display = 'block';
                
                // Animate predicted price count up
                animateNumber(resData.predicted_price, predictedPriceEl, ' EGP', true);
                
                // Animate price per sqm count up
                animateNumber(resData.price_per_sqm, predictedPriceSqmEl, ' EGP / sqm', true);

                // Contextual comparative intelligence
                const regionalMatch = regionalStats.find(r => r.region.toLowerCase() === region.toLowerCase());
                if (regionalMatch) {
                    const diffPct = ((resData.price_per_sqm - regionalMatch.avg_price_sqm) / regionalMatch.avg_price_sqm) * 100;
                    const diffFormatted = Math.abs(Math.round(diffPct));
                    
                    if (diffPct > 5) {
                        comparisonTextEl.innerHTML = `This properties estimated valuation is <strong style="color:#fbbf24">${diffFormatted}% above</strong> the average square meter price in <strong>${region}</strong> (${Math.round(regionalMatch.avg_price_sqm).toLocaleString()} EGP/sqm). This premium is likely driven by type (${type}), layout, or specific finishes described.`;
                    } else if (diffPct < -5) {
                        comparisonTextEl.innerHTML = `This properties estimated valuation represents an excellent deal! It is priced <strong style="color:#10b981">${diffFormatted}% below</strong> the typical average square meter price in <strong>${region}</strong> (${Math.round(regionalMatch.avg_price_sqm).toLocaleString()} EGP/sqm).`;
                    } else {
                        comparisonTextEl.innerHTML = `This property is priced <strong style="color:#10b981">extremely in-line</strong> with standard listings in <strong>${region}</strong>. The predicted square meter price is within ${diffFormatted}% of the regional average (${Math.round(regionalMatch.avg_price_sqm).toLocaleString()} EGP/sqm).`;
                    }
                } else {
                    comparisonTextEl.textContent = `The estimated valuation is highly customized based on active features across the dataset for a ${type} in ${city}, ${region}.`;
                }

                // Scroll to prediction output on mobile
                predictionOutput.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
            }, 800);
        })
        .catch(err => {
            loadingOverlay.classList.remove('active');
            alert(`Valuation failed: ${err.message}`);
        });
    });

    // Animate Number helper
    function animateNumber(targetVal, element, suffix = '', isFloat = false) {
        let currentVal = 0;
        const duration = 1200; // ms
        const steps = 60;
        const stepTime = duration / steps;
        const increment = targetVal / steps;

        let step = 0;
        const timer = setInterval(() => {
            currentVal += increment;
            step++;
            
            if (step >= steps) {
                clearInterval(timer);
                currentVal = targetVal;
            }

            if (isFloat) {
                element.textContent = Math.round(currentVal).toLocaleString() + suffix;
            } else {
                element.textContent = currentVal.toLocaleString() + suffix;
            }
        }, stepTime);
    }
});
