/**
 * 跑道检测Web应用 - 增强功能
 * 对比模式、视频控制、骨架屏
 */

// 全局状态
let comparisonMode = 'slider'; // 'slider', 'side-by-side', '3d'
let isStreamPaused = false;
let currentStreamSpeed = 1;

// DOM元素 - 对比模式
const comparisonModal = document.getElementById('comparisonModal');
const comparisonClose = document.getElementById('comparisonClose');
const comparisonSlider = document.getElementById('comparisonSlider');
const comparisonHandle = document.getElementById('comparisonHandle');
const comparisonBefore = document.querySelector('.comparison-before');
const comparisonAfterImg = document.getElementById('comparisonAfter');
const comparisonBeforeImg = document.getElementById('comparisonBefore');
const toggleViewBtn = document.getElementById('toggleViewBtn');
const flip3DBtn = document.getElementById('flip3DBtn');

// DOM元素 - 视频控制
const streamControlsPanel = document.getElementById('streamControlsPanel');
const streamPlayPauseBtn = document.getElementById('streamPlayPauseBtn');
const streamStatusText = document.getElementById('streamStatusText');

// DOM元素 - 进度条
const progressFill = document.getElementById('progressFill');
const progressText = document.getElementById('progressText');

// 初始化增强功能
document.addEventListener('DOMContentLoaded', () => {
    initComparisonMode();
    initVideoControls();
});

// ==================== 对比模式功能 ====================

function initComparisonMode() {
    if (!comparisonClose) return;
    
    // 关闭对比模态框
    comparisonClose.addEventListener('click', closeComparisonModal);
    comparisonModal.addEventListener('click', (e) => {
        if (e.target === comparisonModal) closeComparisonModal();
    });
    
    // 滑动对比
    let isDragging = false;
    
    comparisonSlider.addEventListener('mousedown', startDrag);
    comparisonSlider.addEventListener('touchstart', startDrag, { passive: true });
    
    document.addEventListener('mousemove', drag);
    document.addEventListener('touchmove', drag, { passive: true });
    
    document.addEventListener('mouseup', stopDrag);
    document.addEventListener('touchend', stopDrag);
    
    function startDrag(e) {
        isDragging = true;
        updateSliderPosition(e);
    }
    
    function drag(e) {
        if (!isDragging) return;
        updateSliderPosition(e);
    }
    
    function stopDrag() {
        isDragging = false;
    }
    
    function updateSliderPosition(e) {
        const rect = comparisonSlider.getBoundingClientRect();
        const clientX = e.touches ? e.touches[0].clientX : e.clientX;
        let percentage = ((clientX - rect.left) / rect.width) * 100;
        percentage = Math.max(0, Math.min(100, percentage));
        
        comparisonAfter.style.width = `${percentage}%`;
        comparisonHandle.style.left = `${percentage}%`;
    }
    
    // 切换视图模式
    toggleViewBtn.addEventListener('click', () => {
        const modes = ['slider', 'side-by-side', '3d'];
        const currentIndex = modes.indexOf(comparisonMode);
        comparisonMode = modes[(currentIndex + 1) % modes.length];
        
        updateComparisonView();
        
        const modeNames = {
            'slider': '滑动对比',
            'side-by-side': '并排对比',
            '3d': '3D翻转'
        };
        showNotification(`切换到${modeNames[comparisonMode]}模式`, 'info');
    });
    
    // 3D翻转
    flip3DBtn.addEventListener('click', () => {
        const flipCard = document.querySelector('.flip-card');
        if (flipCard) {
            flipCard.classList.toggle('flipped');
        }
    });
}

function updateComparisonView() {
    comparisonSlider.className = 'comparison-slider';
    
    switch(comparisonMode) {
        case 'slider':
            comparisonAfter.style.width = '50%';
            comparisonHandle.style.display = 'flex';
            break;
        case 'side-by-side':
            comparisonSlider.classList.add('comparison-side-by-side');
            comparisonAfter.style.width = '100%';
            comparisonHandle.style.display = 'none';
            break;
        case '3d':
            comparisonSlider.classList.add('comparison-3d');
            setup3DFlip();
            break;
    }
}

function setup3DFlip() {
    if (document.querySelector('.flip-card')) return;
    
    const beforeSrc = comparisonBeforeImg.src;
    const afterSrc = comparisonAfterImg.src;
    
    comparisonSlider.innerHTML = `
        <div class="flip-card">
            <div class="flip-card-front">
                <img src="${afterSrc}" alt="检测结果">
                <span class="comparison-label" style="right: 15px;">检测结果（点击翻转）</span>
            </div>
            <div class="flip-card-back">
                <img src="${beforeSrc}" alt="原图">
                <span class="comparison-label" style="left: 15px;">原图</span>
            </div>
        </div>
    `;
    
    // 点击翻转
    comparisonSlider.querySelector('.flip-card').addEventListener('click', function() {
        this.classList.toggle('flipped');
    });
}

function openComparisonModal(originalUrl, resultUrl) {
    comparisonBeforeImg.src = originalUrl;
    comparisonAfterImg.src = resultUrl;
    
    // 重置为滑动模式
    comparisonMode = 'slider';
    comparisonAfter.style.width = '50%';
    comparisonHandle.style.left = '50%';
    comparisonHandle.style.display = 'flex';
    
    comparisonModal.classList.add('active');
}

function closeComparisonModal() {
    comparisonModal.classList.remove('active');
}

// ==================== 视频控制功能 ====================

// 视频流控制状态
let streamControllers = new Map(); // 存储每个流的控制器

function initVideoControls() {
    if (!streamPlayPauseBtn) return;

    // 播放/暂停
    streamPlayPauseBtn.addEventListener('click', () => {
        isStreamPaused = !isStreamPaused;
        updatePlayPauseButton();

        // 控制所有视频流
        document.querySelectorAll('.stream-img').forEach((img, index) => {
            const streamId = img.dataset.streamId || `stream-${index}`;

            if (isStreamPaused) {
                // 暂停：保存当前帧并停止更新
                pauseStream(img, streamId);
            } else {
                // 继续：恢复流
                resumeStream(img, streamId);
            }
        });
    });
}

function updatePlayPauseButton() {
    streamPlayPauseBtn.innerHTML = isStreamPaused ?
        '<i class="fas fa-play"></i>' :
        '<i class="fas fa-pause"></i>';

    if (streamStatusText) {
        streamStatusText.innerHTML = isStreamPaused ?
            '<i class="fas fa-circle" style="color: #ef4444;"></i> 已暂停' :
            '<i class="fas fa-circle" style="color: #22c55e;"></i> 实时检测中';
    }
}

function pauseStream(imgElement, streamId) {
    // 保存当前显示的帧
    const canvas = document.createElement('canvas');
    canvas.width = imgElement.naturalWidth || 640;
    canvas.height = imgElement.naturalHeight || 480;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(imgElement, 0, 0);
    
    // 保存暂停时的帧数据
    const pausedFrame = canvas.toDataURL('image/jpeg');
    
    // 停止原流
    const originalSrc = imgElement.src;
    imgElement.src = pausedFrame;
    
    // 保存控制器状态
    streamControllers.set(streamId, {
        originalSrc: originalSrc,
        pausedFrame: pausedFrame,
        isPaused: true,
        speed: currentStreamSpeed
    });
    
    // 添加暂停样式
    imgElement.style.filter = 'brightness(0.7)';
    imgElement.classList.add('stream-paused');
}

function resumeStream(imgElement, streamId) {
    const controller = streamControllers.get(streamId);
    if (controller && controller.originalSrc) {
        // 恢复源流
        imgElement.src = controller.originalSrc;
        
        // 更新状态
        controller.isPaused = false;
        
        // 移除暂停样式
        imgElement.style.filter = '';
        imgElement.classList.remove('stream-paused');
    }
}

function showVideoControls() {
    if (streamControlsPanel) {
        streamControlsPanel.style.display = 'block';
    }
    // 重置暂停状态
    isStreamPaused = false;
    streamControllers.clear(); // 清除之前的控制器
    updatePlayPauseButton();
}

function hideVideoControls() {
    if (streamControlsPanel) {
        streamControlsPanel.style.display = 'none';
    }
}

// ==================== 进度条更新 ====================

function updateProgress(percentage, message = '') {
    if (progressFill) {
        progressFill.style.width = `${percentage}%`;
    }
    if (progressText) {
        progressText.textContent = message || `${Math.round(percentage)}%`;
    }
}

// ==================== 增强的结果卡片 ====================

function createEnhancedResultCard(result, index) {
    const card = document.createElement('div');
    const isVideoStream = result.media_type === 'video_stream';
    const isVideo = result.media_type === 'video';
    const isImage = result.media_type === 'image';
    
    // 根据类型添加不同的类
    if (isVideoStream) {
        card.className = 'result-card video-stream';
    } else if (isVideo) {
        card.className = 'result-card video-card';
    } else {
        card.className = 'result-card';
    }
    
    let imageHtml = '';
    let badgesHtml = '';
    
    if (isVideoStream) {
        const streamId = `stream-${index}`;
        imageHtml = `
            <div class="card-image">
                <img class="stream-img" src="${result.stream_url}" alt="实时检测流" data-stream-id="${streamId}">
                <div class="detection-badges">
                    <span class="badge warning"><i class="fas fa-broadcast-tower"></i> 实时</span>
                </div>
            </div>
        `;
        showVideoControls();
    } else if (isVideo) {
        imageHtml = `
            <div class="card-image">
                <video src="${result.result_url}" controls></video>
                <div class="detection-badges">
                    <span class="badge"><i class="fas fa-video"></i> 视频</span>
                </div>
            </div>
        `;
    } else if (isImage) {
        const detectionCount = result.detection_info?.count || 0;
        imageHtml = `
            <div class="card-image">
                <img src="${result.result_url}" alt="检测结果">
                <div class="detection-badges">
                    <span class="badge success"><i class="fas fa-bullseye"></i> ${detectionCount} 个目标</span>
                </div>
                ${result.supports_comparison ? `
                    <button class="compare-btn" onclick="openComparisonModal('${result.original_url}', '${result.result_url}')" title="对比查看">
                        <i class="fas fa-columns"></i>
                    </button>
                ` : ''}
                <div class="card-overlay">
                    <div class="card-overlay-content">
                        <h4>检测到目标</h4>
                        <p>${detectionCount} 个</p>
                        <div class="card-actions">
                            <button onclick="openModal('${result.result_url}')">
                                <i class="fas fa-eye"></i> 查看大图
                            </button>
                            ${result.supports_comparison ? `
                                <button class="secondary" onclick="openComparisonModal('${result.original_url}', '${result.result_url}')">
                                    <i class="fas fa-columns"></i> 对比
                                </button>
                            ` : ''}
                        </div>
                    </div>
                </div>
            </div>
        `;
    }
    
    card.innerHTML = `
        ${imageHtml}
        <div class="result-info">
            <p title="${result.original_name}">${result.original_name}</p>
            ${result.detection_info ? `
                <div class="result-meta">
                    ${isImage ? `<span><i class="fas fa-bullseye"></i> ${result.detection_info.count || 0} 个目标</span>` : ''}
                    ${isVideo ? `<span><i class="fas fa-film"></i> ${result.detection_info.frames_processed || 0} 帧</span>` : ''}
                    ${isVideoStream ? `<span><i class="fas fa-broadcast-tower"></i> 实时流</span>` : ''}
                </div>
            ` : ''}
        </div>
    `;
    
    return card;
}

// ==================== 增强的加载动画 ====================

function showSkeletonLoader() {
    const loadingOverlay = document.getElementById('loadingOverlay');
    if (loadingOverlay) {
        loadingOverlay.style.display = 'flex';
        updateProgress(0, '准备检测...');
    }
}

function hideSkeletonLoader() {
    const loadingOverlay = document.getElementById('loadingOverlay');
    if (loadingOverlay) {
        loadingOverlay.style.display = 'none';
    }
}

// 模拟进度更新（实际使用时根据后端进度更新）
function simulateProgress() {
    let progress = 0;
    const interval = setInterval(() => {
        progress += Math.random() * 15;
        if (progress >= 100) {
            progress = 100;
            clearInterval(interval);
        }
        updateProgress(progress, `检测中... ${Math.round(progress)}%`);
    }, 500);
    return interval;
}

// 导出函数供app.js使用
window.openComparisonModal = openComparisonModal;
window.closeComparisonModal = closeComparisonModal;
window.createEnhancedResultCard = createEnhancedResultCard;
window.showSkeletonLoader = showSkeletonLoader;
window.hideSkeletonLoader = hideSkeletonLoader;
window.simulateProgress = simulateProgress;
window.updateProgress = updateProgress;
window.showVideoControls = showVideoControls;
window.hideVideoControls = hideVideoControls;
