import { computed } from 'vue'
import { useI18n } from 'vue-i18n'

type Translate = ReturnType<typeof useI18n>['t']
type StatusTagType = 'success' | 'warning' | 'info' | 'danger'

function useDepartmentHrmOptions(t: Translate) {
  return {
    statusOptions: computed(() => [
      { label: t('hrm.statusActive'), value: 1 },
      { label: t('hrm.statusInactive'), value: 0 }
    ]),
    genderOptions: computed(() => [
      { label: t('hrm.genderMale'), value: 1 },
      { label: t('hrm.genderFemale'), value: 2 }
    ])
  }
}

function useEmployeeHrmOptions(t: Translate) {
  return {
    employeeStatusOptions: computed(() => [
      { label: t('hrm.employeeStatusProbation'), value: 1 },
      { label: t('hrm.employeeStatusFormal'), value: 2 },
      { label: t('hrm.employeeStatusResigned'), value: 3 }
    ]),
    employeeTypeOptions: computed(() => [
      { label: t('hrm.employeeTypeFullTime'), value: 1 },
      { label: t('hrm.employeeTypePartTime'), value: 2 },
      { label: t('hrm.employeeTypeContract'), value: 3 }
    ])
  }
}

function useHrmOptionLists(t: Translate) {
  return { ...useDepartmentHrmOptions(t), ...useEmployeeHrmOptions(t) }
}

function getStatusType(status: number): StatusTagType | undefined {
  const map: Record<number, StatusTagType> = { 1: 'success', 0: 'info' }
  return map[status]
}

function getGenderLabel(gender: number, t: Translate) {
  const map: Record<number, string> = { 1: t('hrm.genderMale'), 2: t('hrm.genderFemale') }
  return map[gender] || String(gender)
}

function getEmployeeStatusLabel(status: number, t: Translate) {
  const map: Record<number, string> = {
    1: t('hrm.employeeStatusProbation'),
    2: t('hrm.employeeStatusFormal'),
    3: t('hrm.employeeStatusResigned')
  }
  return map[status] || String(status)
}

function getEmployeeTypeLabel(type: number, t: Translate) {
  const map: Record<number, string> = {
    1: t('hrm.employeeTypeFullTime'),
    2: t('hrm.employeeTypePartTime'),
    3: t('hrm.employeeTypeContract')
  }
  return map[type] || String(type)
}

function createHrmLabelHelpers(t: Translate) {
  return {
    getStatusType,
    getGenderLabel: (gender: number) => getGenderLabel(gender, t),
    getEmployeeStatusLabel: (status: number) => getEmployeeStatusLabel(status, t),
    getEmployeeTypeLabel: (type: number) => getEmployeeTypeLabel(type, t)
  }
}

export function useHrmOptions(t: Translate) {
  return { ...useHrmOptionLists(t), ...createHrmLabelHelpers(t) }
}
