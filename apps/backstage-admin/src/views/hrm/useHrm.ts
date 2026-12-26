import { computed, onMounted, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { ElMessage, ElMessageBox } from 'element-plus'
import {
  getAllDepartments,
  getDepartmentTree,
  createDepartment,
  updateDepartment,
  deleteDepartment,
  getAllEmployees,
  getEmployeesByDepartment,
  createEmployee,
  updateEmployee,
  deleteEmployee,
  type Department,
  type DepartmentCreateCommand,
  type DepartmentUpdateCommand,
  type Employee,
  type EmployeeCreateCommand,
  type EmployeeUpdateCommand
} from '@/apis/hrm'

export function useHrm() {
  const { t } = useI18n()
  const activeTab = ref('department')
  const deptList = ref<Department[]>([])
  const deptTree = ref<Department[]>([])
  const deptLoading = ref(false)
  const deptDialogVisible = ref(false)
  const deptDialogLoading = ref(false)
  const isDeptEdit = ref(false)
  const createEmptyDepartment = (): Department => ({
    id: undefined,
    departmentCode: '',
    departmentName: '',
    parentId: null,
    parentName: '',
    level: 1,
    leaderId: null,
    leaderName: '',
    phone: '',
    email: '',
    status: 1,
    sort: 0,
    remark: ''
  })
  const deptFormData = ref<Department>(createEmptyDepartment())
  const empList = ref<Employee[]>([])
  const empLoading = ref(false)
  const empDialogVisible = ref(false)
  const empDialogLoading = ref(false)
  const isEmpEdit = ref(false)
  const selectedDeptId = ref<number | null>(null)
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
  const createEmptyEmployeeForm = (departmentId: number): Employee => ({ ...emptyEmployee, departmentId })
  const empFormData = ref<Employee>({ ...emptyEmployee })

  const statusOptions = computed(() => [
    { label: t('hrm.statusActive'), value: 1 },
    { label: t('hrm.statusInactive'), value: 0 }
  ])

  const genderOptions = computed(() => [
    { label: t('hrm.genderMale'), value: 1 },
    { label: t('hrm.genderFemale'), value: 2 }
  ])

  const employeeStatusOptions = computed(() => [
    { label: t('hrm.employeeStatusProbation'), value: 1 },
    { label: t('hrm.employeeStatusFormal'), value: 2 },
    { label: t('hrm.employeeStatusResigned'), value: 3 }
  ])

  const employeeTypeOptions = computed(() => [
    { label: t('hrm.employeeTypeFullTime'), value: 1 },
    { label: t('hrm.employeeTypePartTime'), value: 2 },
    { label: t('hrm.employeeTypeContract'), value: 3 }
  ])

  const loadDepartments = async () => {
    deptLoading.value = true
    try {
      const response = await getAllDepartments()
      deptList.value = response.data || []
    } catch {
      ElMessage.error(t('hrm.loadDepartmentsFailed'))
    } finally {
      deptLoading.value = false
    }
  }

  const loadDepartmentTree = async () => {
    deptLoading.value = true
    try {
      const response = await getDepartmentTree()
      deptTree.value = response.data || []
    } catch {
      ElMessage.error(t('hrm.loadDepartmentTreeFailed'))
    } finally {
      deptLoading.value = false
    }
  }

  const refreshDepartments = async () => {
    await loadDepartments()
    await loadDepartmentTree()
  }

  const handleAddDepartment = () => {
    isDeptEdit.value = false
    deptFormData.value = createEmptyDepartment()
    deptDialogVisible.value = true
  }

  const handleEditDepartment = (row: Department) => {
    isDeptEdit.value = true
    deptFormData.value = { ...row }
    deptDialogVisible.value = true
  }

  const handleDeleteDepartment = async (row: Department) => {
    if (!row.id) return
    try {
      await ElMessageBox.confirm(t('hrm.confirmDeleteDepartment'), t('common.confirm'), { type: 'warning' })
      await deleteDepartment(row.id)
      ElMessage.success(t('hrm.departmentDeleted'))
      await refreshDepartments()
    } catch (error) {
      if (error !== 'cancel') ElMessage.error(t('hrm.deleteDepartmentFailed'))
    }
  }

  const buildDepartmentUpdateCommand = (): DepartmentUpdateCommand => ({
    id: deptFormData.value.id!,
    departmentName: deptFormData.value.departmentName,
    parentId: deptFormData.value.parentId,
    level: deptFormData.value.level,
    leaderId: deptFormData.value.leaderId,
    leaderName: deptFormData.value.leaderName,
    phone: deptFormData.value.phone,
    email: deptFormData.value.email,
    status: deptFormData.value.status,
    sort: deptFormData.value.sort,
    remark: deptFormData.value.remark
  })

  const buildDepartmentCreateCommand = (): DepartmentCreateCommand => ({
    departmentCode: deptFormData.value.departmentCode,
    departmentName: deptFormData.value.departmentName,
    parentId: deptFormData.value.parentId,
    level: deptFormData.value.level,
    leaderId: deptFormData.value.leaderId,
    leaderName: deptFormData.value.leaderName,
    phone: deptFormData.value.phone,
    email: deptFormData.value.email,
    status: deptFormData.value.status,
    sort: deptFormData.value.sort,
    remark: deptFormData.value.remark
  })

  const submitDepartment = async () => {
    if (isDeptEdit.value && deptFormData.value.id) {
      await updateDepartment(buildDepartmentUpdateCommand())
      ElMessage.success(t('hrm.departmentUpdated'))
    } else {
      await createDepartment(buildDepartmentCreateCommand())
      ElMessage.success(t('hrm.departmentCreated'))
    }
    deptDialogVisible.value = false
    await refreshDepartments()
  }

  const handleSubmitDepartment = async () => {
    deptDialogLoading.value = true
    try {
      await submitDepartment()
    } catch {
      ElMessage.error(isDeptEdit.value ? t('hrm.updateDepartmentFailed') : t('hrm.createDepartmentFailed'))
    } finally {
      deptDialogLoading.value = false
    }
  }

  const loadEmployees = async () => {
    empLoading.value = true
    try {
      const response = selectedDeptId.value
        ? await getEmployeesByDepartment(selectedDeptId.value)
        : await getAllEmployees()
      empList.value = response.data || []
    } catch {
      ElMessage.error(t('hrm.loadEmployeesFailed'))
    } finally {
      empLoading.value = false
    }
  }

  const handleAddEmployee = () => {
    isEmpEdit.value = false
    empFormData.value = createEmptyEmployeeForm(selectedDeptId.value || 0)
    empDialogVisible.value = true
  }

  const handleEditEmployee = (row: Employee) => {
    isEmpEdit.value = true
    empFormData.value = { ...row }
    empDialogVisible.value = true
  }

  const handleDeleteEmployee = async (row: Employee) => {
    if (!row.id) return
    try {
      await ElMessageBox.confirm(t('hrm.confirmDeleteEmployee'), t('common.confirm'), { type: 'warning' })
      await deleteEmployee(row.id)
      ElMessage.success(t('hrm.employeeDeleted'))
      await loadEmployees()
    } catch (error) {
      if (error !== 'cancel') ElMessage.error(t('hrm.deleteEmployeeFailed'))
    }
  }

  const buildEmployeeIdentityFields = () => ({
    name: empFormData.value.name,
    gender: empFormData.value.gender,
    birthday: empFormData.value.birthday,
    idCard: empFormData.value.idCard
  })

  const buildEmployeeContactFields = () => ({
    mobile: empFormData.value.mobile,
    email: empFormData.value.email,
    departmentId: empFormData.value.departmentId,
    departmentName: empFormData.value.departmentName,
    positionId: empFormData.value.positionId,
    positionName: empFormData.value.positionName
  })

  const buildEmployeeEmploymentFields = () => ({
    employeeStatus: empFormData.value.employeeStatus,
    employeeType: empFormData.value.employeeType,
    entryDate: empFormData.value.entryDate,
    contractStartDate: empFormData.value.contractStartDate,
    contractEndDate: empFormData.value.contractEndDate,
    baseSalary: empFormData.value.baseSalary,
    bankName: empFormData.value.bankName,
    bankAccount: empFormData.value.bankAccount
  })

  const buildEmployeeExtraFields = () => ({
    emergencyContact: empFormData.value.emergencyContact,
    emergencyPhone: empFormData.value.emergencyPhone,
    address: empFormData.value.address,
    remark: empFormData.value.remark
  })

  const buildEmployeeUpdateCommand = (): EmployeeUpdateCommand => ({
    id: empFormData.value.id!,
    ...buildEmployeeIdentityFields(),
    ...buildEmployeeContactFields(),
    ...buildEmployeeEmploymentFields(),
    ...buildEmployeeExtraFields()
  })

  const buildEmployeeCreateCommand = (): EmployeeCreateCommand => ({
    employeeNo: empFormData.value.employeeNo,
    ...buildEmployeeIdentityFields(),
    ...buildEmployeeContactFields(),
    ...buildEmployeeEmploymentFields(),
    ...buildEmployeeExtraFields()
  })

  const submitEmployee = async () => {
    if (isEmpEdit.value && empFormData.value.id) {
      await updateEmployee(buildEmployeeUpdateCommand())
      ElMessage.success(t('hrm.employeeUpdated'))
    } else {
      await createEmployee(buildEmployeeCreateCommand())
      ElMessage.success(t('hrm.employeeCreated'))
    }
    empDialogVisible.value = false
    await loadEmployees()
  }

  const handleSubmitEmployee = async () => {
    empDialogLoading.value = true
    try {
      await submitEmployee()
    } catch {
      ElMessage.error(isEmpEdit.value ? t('hrm.updateEmployeeFailed') : t('hrm.createEmployeeFailed'))
    } finally {
      empDialogLoading.value = false
    }
  }

  const handleDeptChange = (departmentId: number | null) => {
    selectedDeptId.value = departmentId
    loadEmployees()
  }

  const getStatusType = (status: number): 'success' | 'warning' | 'info' | 'danger' | undefined => {
    const map: Record<number, 'success' | 'warning' | 'info' | 'danger'> = {
      1: 'success',
      0: 'info'
    }
    return map[status]
  }

  const getGenderLabel = (gender: number) => {
    const map: Record<number, string> = {
      1: t('hrm.genderMale'),
      2: t('hrm.genderFemale')
    }
    return map[gender] || String(gender)
  }

  const getEmployeeStatusLabel = (status: number) => {
    const map: Record<number, string> = {
      1: t('hrm.employeeStatusProbation'),
      2: t('hrm.employeeStatusFormal'),
      3: t('hrm.employeeStatusResigned')
    }
    return map[status] || String(status)
  }

  const getEmployeeTypeLabel = (type: number) => {
    const map: Record<number, string> = {
      1: t('hrm.employeeTypeFullTime'),
      2: t('hrm.employeeTypePartTime'),
      3: t('hrm.employeeTypeContract')
    }
    return map[type] || String(type)
  }

  onMounted(async () => {
    await refreshDepartments()
    await loadEmployees()
  })

  return {
    activeTab,
    deptList,
    deptTree,
    deptLoading,
    deptDialogVisible,
    deptDialogLoading,
    isDeptEdit,
    deptFormData,
    empList,
    empLoading,
    empDialogVisible,
    empDialogLoading,
    isEmpEdit,
    selectedDeptId,
    empFormData,
    statusOptions,
    genderOptions,
    employeeStatusOptions,
    employeeTypeOptions,
    loadDepartmentTree,
    loadEmployees,
    handleAddDepartment,
    handleEditDepartment,
    handleDeleteDepartment,
    handleSubmitDepartment,
    handleAddEmployee,
    handleEditEmployee,
    handleDeleteEmployee,
    handleSubmitEmployee,
    handleDeptChange,
    getStatusType,
    getGenderLabel,
    getEmployeeStatusLabel,
    getEmployeeTypeLabel
  }
}
