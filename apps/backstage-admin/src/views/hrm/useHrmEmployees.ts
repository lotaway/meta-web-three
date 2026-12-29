import { ref, type Ref } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import {
  getAllEmployees,
  getEmployeesByDepartment,
  createEmployee,
  updateEmployee,
  deleteEmployee,
  type Employee,
  type EmployeeCreateCommand,
  type EmployeeUpdateCommand
} from '@/apis/hrm'
import { useI18n } from 'vue-i18n'

type Translate = ReturnType<typeof useI18n>['t']
type Disposed = Ref<boolean>

const emptyEmployee: Employee = {
  id: undefined,
  employeeNo: '',
  name: '',
  gender: 1,
  birthday: '',
  idCard: '',
  mobile: '',
  email: '',
  departmentId: 0,
  departmentName: '',
  positionId: 0,
  positionName: '',
  employeeStatus: 1,
  employeeType: 1,
  entryDate: '',
  contractStartDate: '',
  contractEndDate: '',
  baseSalary: 0,
  bankName: '',
  bankAccount: '',
  emergencyContact: '',
  emergencyPhone: '',
  address: '',
  remark: ''
}

function createEmployeeState() {
  return {
    empList: ref<Employee[]>([]),
    empLoading: ref(false),
    empDialogVisible: ref(false),
    empDialogLoading: ref(false),
    isEmpEdit: ref(false),
    selectedDeptId: ref<number | null>(null),
    empFormData: ref<Employee>({ ...emptyEmployee })
  }
}

type EmployeeState = ReturnType<typeof createEmployeeState>

function createEmptyEmployeeForm(departmentId: number): Employee {
  return { ...emptyEmployee, departmentId }
}

interface EmployeeLoadContext {
  state: EmployeeState
  departmentId: number | null
  requestId: number
  currentRequestId: () => number
  disposed: Disposed
  t: Translate
}

async function loadEmployeeList({ state, departmentId, requestId, currentRequestId, disposed, t }: EmployeeLoadContext) {
  state.empLoading.value = true
  try {
    const response = departmentId ? await getEmployeesByDepartment(departmentId) : await getAllEmployees()
    if (isCurrentEmployeeRequest(state, departmentId, requestId, currentRequestId, disposed)) state.empList.value = response.data || []
  } catch (error: unknown) {
    if (isCurrentEmployeeRequest(state, departmentId, requestId, currentRequestId, disposed)) {
      console.error('Failed to load employees:', error)
      ElMessage.error(t('hrm.loadEmployeesFailed'))
    }
  } finally {
    if (!disposed.value && requestId === currentRequestId()) state.empLoading.value = false
  }
}

function isCurrentEmployeeRequest(state: EmployeeState, departmentId: number | null, requestId: number, currentRequestId: () => number, disposed: Disposed) {
  return !disposed.value && requestId === currentRequestId() && departmentId === state.selectedDeptId.value
}

function useEmployeeLoaders(state: EmployeeState, disposed: Disposed, t: Translate) {
  let employeeRequestId = 0
  const loadEmployees = () => {
    const departmentId = state.selectedDeptId.value
    return loadEmployeeList({ state, departmentId, requestId: ++employeeRequestId, currentRequestId: () => employeeRequestId, disposed, t })
  }
  return { loadEmployees }
}

type EmployeeLoaders = ReturnType<typeof useEmployeeLoaders>

function buildEmployeeIdentityFields(state: EmployeeState) {
  const form = state.empFormData.value
  return { name: form.name, gender: form.gender, birthday: form.birthday, idCard: form.idCard }
}

function buildEmployeeContactFields(state: EmployeeState) {
  const form = state.empFormData.value
  return {
    mobile: form.mobile,
    email: form.email,
    departmentId: form.departmentId,
    departmentName: form.departmentName,
    positionId: form.positionId,
    positionName: form.positionName
  }
}

function buildEmployeeEmploymentFields(state: EmployeeState) {
  const form = state.empFormData.value
  return {
    employeeStatus: form.employeeStatus,
    employeeType: form.employeeType,
    entryDate: form.entryDate,
    contractStartDate: form.contractStartDate,
    contractEndDate: form.contractEndDate,
    baseSalary: form.baseSalary,
    bankName: form.bankName,
    bankAccount: form.bankAccount
  }
}

function buildEmployeeExtraFields(state: EmployeeState) {
  const form = state.empFormData.value
  return { emergencyContact: form.emergencyContact, emergencyPhone: form.emergencyPhone, address: form.address, remark: form.remark }
}

function buildEmployeeUpdateCommand(state: EmployeeState, id: number): EmployeeUpdateCommand {
  return {
    id,
    ...buildEmployeeIdentityFields(state),
    ...buildEmployeeContactFields(state),
    ...buildEmployeeEmploymentFields(state),
    ...buildEmployeeExtraFields(state)
  }
}

function buildEmployeeCreateCommand(state: EmployeeState): EmployeeCreateCommand {
  return {
    employeeNo: state.empFormData.value.employeeNo,
    ...buildEmployeeIdentityFields(state),
    ...buildEmployeeContactFields(state),
    ...buildEmployeeEmploymentFields(state),
    ...buildEmployeeExtraFields(state)
  }
}

async function deleteEmployeeAction(row: Employee, loaders: EmployeeLoaders, t: Translate) {
  if (!row.id) return
  try {
    await ElMessageBox.confirm(t('hrm.confirmDeleteEmployee'), t('common.confirm'), { type: 'warning' })
    await deleteEmployee(row.id)
    ElMessage.success(t('hrm.employeeDeleted'))
    await loaders.loadEmployees()
  } catch (error: unknown) {
    if (error === 'cancel' || error === 'close') return
    console.error('Failed to delete employee:', error)
    ElMessage.error(t('hrm.deleteEmployeeFailed'))
  }
}

async function submitEmployeeAction(state: EmployeeState, loaders: EmployeeLoaders, t: Translate) {
  if (state.isEmpEdit.value && state.empFormData.value.id) {
    await updateEmployee(buildEmployeeUpdateCommand(state, state.empFormData.value.id))
    ElMessage.success(t('hrm.employeeUpdated'))
  } else {
    await createEmployee(buildEmployeeCreateCommand(state))
    ElMessage.success(t('hrm.employeeCreated'))
  }
  state.empDialogVisible.value = false
  await loaders.loadEmployees()
}

async function handleSubmitEmployeeAction(state: EmployeeState, loaders: EmployeeLoaders, t: Translate) {
  state.empDialogLoading.value = true
  try {
    await submitEmployeeAction(state, loaders, t)
  } catch (error: unknown) {
    console.error('Failed to save employee:', error)
    ElMessage.error(state.isEmpEdit.value ? t('hrm.updateEmployeeFailed') : t('hrm.createEmployeeFailed'))
  } finally {
    state.empDialogLoading.value = false
  }
}

function useEmployeeActions(state: EmployeeState, loaders: EmployeeLoaders, t: Translate) {
  const handleAddEmployee = () => {
    state.isEmpEdit.value = false
    state.empFormData.value = createEmptyEmployeeForm(state.selectedDeptId.value || 0)
    state.empDialogVisible.value = true
  }
  const handleEditEmployee = (row: Employee) => {
    state.isEmpEdit.value = true
    state.empFormData.value = { ...row }
    state.empDialogVisible.value = true
  }
  const handleDeleteEmployee = (row: Employee) => deleteEmployeeAction(row, loaders, t)
  const handleSubmitEmployee = () => handleSubmitEmployeeAction(state, loaders, t)
  const handleDeptChange = (departmentId: number | null) => {
    state.selectedDeptId.value = departmentId
    return loaders.loadEmployees()
  }
  return { handleAddEmployee, handleEditEmployee, handleDeleteEmployee, handleSubmitEmployee, handleDeptChange }
}

export function useHrmEmployees(t: Translate, disposed: Disposed) {
  const state = createEmployeeState()
  const loaders = useEmployeeLoaders(state, disposed, t)
  const actions = useEmployeeActions(state, loaders, t)
  return { ...state, ...loaders, ...actions }
}
