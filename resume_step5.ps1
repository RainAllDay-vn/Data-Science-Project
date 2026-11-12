# Script tiện ích để tiếp tục chạy Step 5 (Tự động nhận diện và tiếp tục các repo chưa làm)
cd "D:\Funfkfdkafda\DataS\Code\DSP\Data-Science-Project"

# Chạy tiếp Tier Medium (10 workers tối đa công suất)
& "D:\Funfkfdkafda\DataS\.venv\Scripts\python.exe" src/process/step5_get_train_by_repo.py --tier medium

# Hoặc nếu muốn chạy thông suốt toàn bộ các Tier còn lại (Medium -> Large -> Heavy), bỏ comment dòng dưới:
# & "D:\Funfkfdkafda\DataS\.venv\Scripts\python.exe" src/process/step5_get_train_by_repo.py --tier "medium,large,heavy"
