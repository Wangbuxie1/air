/**
 * 跑道检测Web应用 - 前端交互逻辑
 */

// 全局状态
let selectedFiles = [];
let isProcessing = false;

// DOM元素
const uploadZone = document.getElementById('uploadZone');
const fileInput = document.getElementById('fileInput');
const previewPanel = document.getElementById('previewPanel');
const previewGrid = document.getElementById('previewGrid');
const fileCount = document.getElementById('fileCount');
const detectBtn = document.getElementById('detectBtn');
const clearFilesBtn = document.getElementById('clearFilesBtn');
const resultsPanel = document.getElementById('resultsPanel');
const resultsGrid = document.getElementById('resultsGrid');
const resultStats = document.getElementById('resultStats');
const loadingOverlay = document.getElementById('loadingOverlay');
const confSlider = document.getElementById('confSlider');
const confValue = document.getElementById('confValue');
const clearBtn = document.getElementById('clearBtn');
const imageModal = document.getElementById('imageModal');
const modalImage = document.getElementById('modalImage');
const modalClose = document.querySelector('.modal-close');

// 初始化
document.addEventListener('DOMContentLoaded', () => {
    initEventListeners();
    loadStats();
    loadHistory();
});

// 事件监听
function initEventListeners() {
    // 上传区域点击
    uploadZone.addEventListener('click', () => fileInput.click());
    
    // 文件选择
    fileInput.addEventListener('change', handleFileSelect);
    
    // 拖拽上传
    uploadZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadZone.classList.add('dragover');
    });
    
    uploadZone.addEventListener('dragleave', () => {
        uploadZone.classList.remove('dragover');
    });
    
    uploadZone.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadZone.classList.remove('dragover');
        handleFiles(e.dataTransfer.files);
    });
    
    // 检测按钮
    detectBtn.addEventListener('click', startDetection);
    
    // 清空文件按钮
    clearFilesBtn.addEventListener('click', clearFiles);
    
    // 清空历史按钮
    clearBtn.addEventListener('click', clearHistory);
    
    // 置信度滑块
    confSlider.addEventListener('input', (e) => {
        confValue.textContent = e.target.value;
    });
    
    // 模态框关闭
    modalClose.addEventListener('click', closeModal);
    imageModal.addEventListener('click', (e) => {
        if (e.target === imageModal) closeModal();
    });
    
    // 导航切换
    document.querySelectorAll('.nav-item').forEach(item => {
        item.addEventListener('click', (e) => {
            e.preventDefault();
            const section = item.dataset.section;
            switchSection(section);
            
            // 更新活动状态
            document.querySelectorAll('.nav-item').forEach(nav => nav.classList.remove('active'));
            item.classList.add('active');
        });
    });
    
    // 刷新历史
    document.getElementById('refreshHistoryBtn')?.addEventListener('click', loadHistory);
}

// 处理文件选择
function handleFileSelect(e) {
    handleFiles(e.target.files);
}

// 处理文件
function handleFiles(files) {
    const validFiles = Array.from(files).filter(file => {
        const ext = file.name.split('.').pop().toLowerCase();
        return ['jpg', 'jpeg', 'png', 'bmp', 'webp', 'tiff', 'mp4', 'avi', 'mov', 'mkv', 'wmv', 'webm'].includes(ext);
    });
    
    if (validFiles.length === 0) {
        showNotification('请选择有效的图片或视频文件', 'error');
        return;
    }
    
    selectedFiles = [...selectedFiles, ...validFiles];
    updatePreview();
}

// 更新预览
function updatePreview() {
    if (selectedFiles.length === 0) {
        previewPanel.style.display = 'none';
        detectBtn.disabled = true;
        return;
    }
    
    previewPanel.style.display = 'block';
    fileCount.textContent = `${selectedFiles.length} 个文件`;
    detectBtn.disabled = false;
    
    previewGrid.innerHTML = '';
    
    selectedFiles.forEach((file, index) => {
        const isVideo = file.type.startsWith('video/');
        const previewItem = document.createElement('div');
        previewItem.className = 'preview-item';
        
        if (isVideo) {
            const video = document.createElement('video');
            video.src = URL.createObjectURL(file);
            previewItem.appendChild(video);
        } else {
            const img = document.createElement('img');
            img.src = URL.createObjectURL(file);
            previewItem.appendChild(img);
        }
        
        const info = document.createElement('div');
        info.className = 'preview-info';
        info.innerHTML = `
            <p title="${file.name}">${file.name}</p>
            <p style="font-size: 11px; margin-top: 4px;">${formatFileSize(file.size)}</p>
        `;
        previewItem.appendChild(info);
        
        // 删除按钮
        const deleteBtn = document.createElement('button');
        deleteBtn.innerHTML = '<i class="fas fa-times"></i>';
        deleteBtn.style.cssText = `
            position: absolute;
            top: 8px;
            right: 8px;
            width: 28px;
            height: 28px;
            border: none;
            border-radius: 50%;
            background: rgba(239, 68, 68, 0.9);
            color: white;
            cursor: pointer;
            display: flex;
            align-items: center;
            justify-content: center;
        `;
        deleteBtn.onclick = () => removeFile(index);
        previewItem.style.position = 'relative';
        previewItem.appendChild(deleteBtn);
        
        previewGrid.appendChild(previewItem);
    });
}

// 移除文件
function removeFile(index) {
    selectedFiles.splice(index, 1);
    updatePreview();
}

// 清空文件
function clearFiles() {
    selectedFiles = [];
    fileInput.value = '';
    updatePreview();
}

// 开始检测
async function startDetection() {
    if (selectedFiles.length === 0 || isProcessing) return;
    
    isProcessing = true;
    
    // 使用骨架屏加载动画
    if (typeof showSkeletonLoader === 'function') {
        showSkeletonLoader();
    } else {
        loadingOverlay.style.display = 'flex';
    }
    
    // 开始模拟进度
    let progressInterval;
    if (typeof simulateProgress === 'function') {
        progressInterval = simulateProgress();
    }
    
    detectBtn.disabled = true;
    
    const formData = new FormData();
    selectedFiles.forEach(file => formData.append('files', file));
    formData.append('conf', confSlider.value);
    
    try {
        const response = await fetch('/detect', {
            method: 'POST',
            body: formData
        });
        
        const data = await response.json();
        
        // 清除进度模拟
        if (progressInterval) clearInterval(progressInterval);
        
        if (data.success) {
            showResults(data);
            showNotification(`成功检测 ${data.completed}/${data.total} 个文件`, 'success');
            loadStats();
            loadHistory();
        } else {
            showNotification(data.error || '检测失败', 'error');
        }
    } catch (error) {
        if (progressInterval) clearInterval(progressInterval);
        showNotification('网络错误，请重试', 'error');
        console.error(error);
    } finally {
        isProcessing = false;
        if (typeof hideSkeletonLoader === 'function') {
            hideSkeletonLoader();
        } else {
            loadingOverlay.style.display = 'none';
        }
        detectBtn.disabled = false;
    }
}

// 显示结果
function showResults(data) {
    resultsPanel.style.display = 'block';
    resultStats.innerHTML = `
        <span style="color: var(--success-color);">
            <i class="fas fa-check-circle"></i> 成功: ${data.completed}
        </span>
        <span style="color: var(--text-secondary); margin-left: 16px;">
            <i class="fas fa-file"></i> 总计: ${data.total}
        </span>
    `;
    
    resultsGrid.innerHTML = '';
    
    // 检查是否有视频流，显示视频控制面板
    const hasVideoStream = data.results.some(r => r.media_type === 'video_stream');
    if (hasVideoStream && typeof showVideoControls === 'function') {
        showVideoControls();
    } else if (typeof hideVideoControls === 'function') {
        hideVideoControls();
    }
    
    data.results.forEach((result, index) => {
        // 使用增强版卡片（如果可用）
        if (typeof createEnhancedResultCard === 'function') {
            const card = createEnhancedResultCard(result, index);
            resultsGrid.appendChild(card);
        } else {
            // 回退到旧版显示
            createLegacyResultItem(result, index);
        }
    });
    
    // 滚动到结果区域
    resultsPanel.scrollIntoView({ behavior: 'smooth' });
}

// 旧版结果显示（回退）
function createLegacyResultItem(result, index) {
    const resultItem = document.createElement('div');
    resultItem.className = 'result-item';
    
    if (result.error) {
        resultItem.innerHTML = `
            <div style="padding: 20px; text-align: center; color: var(--danger-color);">
                <i class="fas fa-exclamation-circle" style="font-size: 32px;"></i>
                <p style="margin-top: 8px;">${result.error}</p>
            </div>
        `;
    } else {
        const isVideo = result.media_type === 'video';
        const isVideoStream = result.media_type === 'video_stream';
        const isImage = result.media_type === 'image';
        
        if (isVideoStream) {
            const streamContainer = document.createElement('div');
            streamContainer.style.cssText = 'position: relative; width: 100%; background: #000;';
            
            const streamImg = document.createElement('img');
            streamImg.src = result.stream_url;
            streamImg.style.cssText = 'width: 100%; display: block;';
            streamImg.alt = '实时检测流';
            
            const statusBadge = document.createElement('div');
            statusBadge.className = 'stream-status';
            statusBadge.innerHTML = '<i class="fas fa-circle" style="color: #ef4444;"></i> 实时检测中';
            statusBadge.style.cssText = `
                position: absolute;
                top: 10px;
                left: 10px;
                background: rgba(0,0,0,0.7);
                color: white;
                padding: 5px 10px;
                border-radius: 4px;
                font-size: 12px;
                z-index: 10;
            `;
            
            streamImg.onload = () => {
                statusBadge.innerHTML = '<i class="fas fa-circle" style="color: #22c55e;"></i> 实时检测中';
            };
            
            streamContainer.appendChild(streamImg);
            streamContainer.appendChild(statusBadge);
            resultItem.appendChild(streamContainer);
        } else if (isVideo) {
            const video = document.createElement('video');
            video.src = result.result_url;
            video.controls = true;
            resultItem.appendChild(video);
        } else {
            const img = document.createElement('img');
            img.src = result.result_url;
            img.style.cursor = 'pointer';
            img.onclick = () => openModal(result.result_url);
            resultItem.appendChild(img);
        }
        
        const info = document.createElement('div');
        info.className = 'result-info';
        info.innerHTML = `<p title="${result.original_name}">${result.original_name}</p>`;
        resultItem.appendChild(info);
    }
    
    resultsGrid.appendChild(resultItem);
}

// 加载统计信息
async function loadStats() {
    try {
        const response = await fetch('/stats');
        const data = await response.json();
        
        if (!data.error) {
            document.getElementById('statImages').textContent = data.images;
            document.getElementById('statVideos').textContent = data.videos;
            document.getElementById('statTotal').textContent = data.total_processed;
        }
    } catch (error) {
        console.error('加载统计失败:', error);
    }
}

// 加载历史记录
async function loadHistory() {
    try {
        const response = await fetch('/history');
        const data = await response.json();
        
        const historyList = document.getElementById('historyList');
        
        if (!data.history || data.history.length === 0) {
            historyList.innerHTML = `
                <div class="empty-state">
                    <i class="fas fa-inbox"></i>
                    <p>暂无检测记录</p>
                </div>
            `;
            return;
        }
        
        historyList.innerHTML = '';
        
        data.history.slice().reverse().forEach(item => {
            const historyItem = document.createElement('div');
            historyItem.className = 'history-item';
            
            const isImage = item.type === 'image';
            const date = new Date(item.timestamp);
            
            historyItem.innerHTML = `
                <div class="history-icon">
                    <i class="fas fa-${isImage ? 'image' : 'video'}"></i>
                </div>
                <div class="history-details">
                    <h5 title="${item.filename}">${item.filename}</h5>
                    <p>${date.toLocaleString('zh-CN')}</p>
                </div>
                <span class="history-status success">
                    <i class="fas fa-check"></i> 完成
                </span>
            `;
            
            historyList.appendChild(historyItem);
        });
    } catch (error) {
        console.error('加载历史失败:', error);
    }
}

// 清空历史
async function clearHistory() {
    if (!confirm('确定要清空所有历史文件吗？')) return;
    
    try {
        const response = await fetch('/reset', { method: 'POST' });
        const data = await response.json();
        
        showNotification(data.message, 'success');
        
        // 清空界面
        selectedFiles = [];
        fileInput.value = '';
        updatePreview();
        resultsPanel.style.display = 'none';
        resultsGrid.innerHTML = '';
        
        loadStats();
        loadHistory();
    } catch (error) {
        showNotification('清空失败', 'error');
    }
}

// 切换区域
function switchSection(section) {
    document.querySelectorAll('.section').forEach(s => s.classList.remove('active'));
    document.getElementById(`${section}-section`).classList.add('active');
    
    if (section === 'stats') {
        loadStats();
    } else if (section === 'history') {
        loadHistory();
    }
}

// 打开模态框
function openModal(src) {
    modalImage.src = src;
    imageModal.classList.add('active');
    document.body.style.overflow = 'hidden';
}

// 关闭模态框
function closeModal() {
    imageModal.classList.remove('active');
    document.body.style.overflow = '';
}

// 格式化文件大小
function formatFileSize(bytes) {
    if (bytes === 0) return '0 B';
    const k = 1024;
    const sizes = ['B', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
}

// 显示通知
function showNotification(message, type = 'info') {
    const notification = document.createElement('div');
    notification.style.cssText = `
        position: fixed;
        top: 24px;
        right: 24px;
        padding: 16px 24px;
        border-radius: 12px;
        color: white;
        font-weight: 500;
        z-index: 3000;
        animation: slideIn 0.3s ease;
        backdrop-filter: blur(10px);
    `;
    
    const colors = {
        success: 'rgba(16, 185, 129, 0.9)',
        error: 'rgba(239, 68, 68, 0.9)',
        warning: 'rgba(245, 158, 11, 0.9)',
        info: 'rgba(79, 70, 229, 0.9)'
    };
    
    notification.style.background = colors[type] || colors.info;
    notification.textContent = message;
    
    document.body.appendChild(notification);
    
    setTimeout(() => {
        notification.style.animation = 'slideOut 0.3s ease';
        setTimeout(() => notification.remove(), 300);
    }, 3000);
}

// 添加动画样式
const style = document.createElement('style');
style.textContent = `
    @keyframes slideIn {
        from { transform: translateX(100%); opacity: 0; }
        to { transform: translateX(0); opacity: 1; }
    }
    @keyframes slideOut {
        from { transform: translateX(0); opacity: 1; }
        to { transform: translateX(100%); opacity: 0; }
    }
`;
document.head.appendChild(style);

// 键盘快捷键
document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
        closeModal();
    }
});








