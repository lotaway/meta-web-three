import { onMounted } from 'vue'
import { useI18n } from 'vue-i18n'
import { useRouter } from 'vue-router'
import { useSchedulingActions } from './useSchedulingActions'
import { useSchedulingState } from './useSchedulingState'

export function useScheduling() {
  const { t } = useI18n()
  const router = useRouter()
  const state = useSchedulingState(t)
  const actions = useSchedulingActions(state, t, router)
  onMounted(() => {
    void Promise.all([actions.getList(), actions.loadOverdue(), actions.loadResources()])
  })
  return { ...state, ...actions }
}
