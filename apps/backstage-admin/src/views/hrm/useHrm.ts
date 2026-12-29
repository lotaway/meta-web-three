import { onBeforeUnmount, onMounted, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { useHrmDepartments } from './useHrmDepartments'
import { useHrmEmployees } from './useHrmEmployees'
import { useHrmOptions } from './useHrmOptions'

export function useHrm() {
  const { t } = useI18n()
  const activeTab = ref('department')
  const disposed = ref(false)
  const departments = useHrmDepartments(t, disposed)
  const employees = useHrmEmployees(t, disposed)
  const options = useHrmOptions(t)
  onMounted(async () => {
    await departments.refreshDepartments()
    if (!disposed.value) await employees.loadEmployees()
  })
  onBeforeUnmount(() => { disposed.value = true })
  return { activeTab, ...departments, ...employees, ...options }
}
