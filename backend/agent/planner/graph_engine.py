from typing import Dict, List, Optional

from backend.agent.state.models import Task, TaskStatus


class TaskGraphEngine:
    """
    Engine to manage a Directed Acyclic Graph (DAG) of tasks.
    It evaluates dependencies and transitions task statuses.
    """

    def __init__(self):
        self.tasks: Dict[str, Task] = {}

    def add_task(self, task: Task):
        self.tasks[task.task_id] = task

    def get_task(self, task_id: str) -> Optional[Task]:
        return self.tasks.get(task_id)

    def update_task_status(self, task_id: str, new_status: TaskStatus):
        if task_id in self.tasks:
            self.tasks[task_id].status = new_status
            self._evaluate_readiness()

    def _evaluate_readiness(self):
        """
        Transitions tasks from PENDING to READY if dependencies are met.
        Transitions tasks to BLOCKED if a dependency has failed.
        """
        for task in self.tasks.values():
            if task.status in [TaskStatus.PENDING, TaskStatus.BLOCKED]:
                all_deps_success = True
                any_dep_failed = False

                for dep_id in task.dependencies:
                    dep_task = self.tasks.get(dep_id)
                    if not dep_task:
                        continue  # Missing dependencies could be handled as errors in a real system

                    if dep_task.status in [TaskStatus.FAILED, TaskStatus.CANCELLED]:
                        any_dep_failed = True
                    elif dep_task.status != TaskStatus.SUCCESS:
                        all_deps_success = False

                if any_dep_failed:
                    task.status = TaskStatus.BLOCKED
                elif all_deps_success:
                    task.status = TaskStatus.READY

    def get_ready_tasks(self) -> List[Task]:
        """Returns a list of tasks that have all dependencies met and are ready to execute."""
        self._evaluate_readiness()
        return [task for task in self.tasks.values() if task.status == TaskStatus.READY]

    def has_pending_tasks(self) -> bool:
        """Checks if there's any active task remaining in the graph."""
        return any(
            task.status
            in [
                TaskStatus.PENDING,
                TaskStatus.READY,
                TaskStatus.RUNNING,
                TaskStatus.RETRYING,
                TaskStatus.AWAITING_APPROVAL,
                TaskStatus.AWAITING_CLARIFICATION,
            ]
            for task in self.tasks.values()
        )

    def build_from_dict(self, tasks_data: List[dict]):
        for t_data in tasks_data:
            task = Task(**t_data)
            self.add_task(task)
        self._evaluate_readiness()
