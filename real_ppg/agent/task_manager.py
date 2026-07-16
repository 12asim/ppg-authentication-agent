from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional
from uuid import uuid4


class TaskStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class Task:
    description: str
    id: str = field(default_factory=lambda: str(uuid4()))
    status: TaskStatus = TaskStatus.PENDING
    metadata: Dict[str, Any] = field(default_factory=dict)
    result: Optional[Any] = None


class TaskManager:
    def __init__(self):
        self._tasks: Dict[str, Task] = {}

    def add_task(self, description: str, metadata: Optional[Dict[str, Any]] = None) -> Task:
        task = Task(description=description, metadata=metadata or {})
        self._tasks[task.id] = task
        return task

    def get_task(self, task_id: str) -> Optional[Task]:
        return self._tasks.get(task_id)

    def update_status(self, task_id: str, status: TaskStatus, result: Optional[Any] = None) -> Optional[Task]:
        task = self.get_task(task_id)

        if task is None:
            return None

        task.status = status

        if result is not None:
            task.result = result

        return task

    def pending_tasks(self) -> List[Task]:
        return self.tasks_by_status(TaskStatus.PENDING)

    def running_tasks(self) -> List[Task]:
        return self.tasks_by_status(TaskStatus.RUNNING)

    def completed_tasks(self) -> List[Task]:
        return self.tasks_by_status(TaskStatus.COMPLETED)

    def tasks_by_status(self, status: TaskStatus) -> List[Task]:
        return [task for task in self._tasks.values() if task.status == status]

    def all_tasks(self) -> List[Task]:
        return list(self._tasks.values())
