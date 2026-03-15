const submitForm = document.getElementById("submit-form");
const submitResult = document.getElementById("submit-result");
const lookupForm = document.getElementById("lookup-form");
const taskIdInput = document.getElementById("task-id");
const taskResult = document.getElementById("task-result");
const queueResult = document.getElementById("queue-result");
const refreshQueueButton = document.getElementById("refresh-queue");

async function fetchJson(url, options) {
  const response = await fetch(url, options);
  const payload = await response.json();
  if (!response.ok) {
    throw new Error(JSON.stringify(payload, null, 2));
  }
  return payload;
}

async function refreshQueue() {
  try {
    const payload = await fetchJson("/queue");
    queueResult.textContent = JSON.stringify(payload, null, 2);
  } catch (error) {
    queueResult.textContent = String(error);
  }
}

async function pollTask(taskId) {
  const payload = await fetchJson(`/status/${taskId}`);
  taskResult.textContent = JSON.stringify(payload, null, 2);
  if (payload.status === "pending" || payload.status === "processing") {
    window.setTimeout(() => pollTask(taskId), 1500);
  }
}

submitForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const formData = new FormData(submitForm);
  submitResult.textContent = "提交中...";

  try {
    const payload = await fetchJson("/submit", {
      method: "POST",
      body: formData,
    });
    submitResult.textContent = JSON.stringify(payload, null, 2);
    taskIdInput.value = payload.task_id;
    await refreshQueue();
    await pollTask(payload.task_id);
  } catch (error) {
    submitResult.textContent = String(error);
  }
});

lookupForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!taskIdInput.value.trim()) {
    taskResult.textContent = "请输入 task_id";
    return;
  }

  try {
    const payload = await fetchJson(`/result/${taskIdInput.value.trim()}`);
    taskResult.textContent = JSON.stringify(payload, null, 2);
  } catch (error) {
    taskResult.textContent = String(error);
  }
});

refreshQueueButton.addEventListener("click", refreshQueue);
refreshQueue();
