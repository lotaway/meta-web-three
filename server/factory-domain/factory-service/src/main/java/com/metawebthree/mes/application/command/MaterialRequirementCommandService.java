package com.metawebthree.mes.application.command;

import com.metawebthree.mes.domain.entity.MaterialRequirement;
import com.metawebthree.mes.domain.repository.MaterialRequirementRepository;
import java.math.BigDecimal;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

@Service
@Transactional
public class MaterialRequirementCommandService {

    private final MaterialRequirementRepository repository;

    public MaterialRequirementCommandService(MaterialRequirementRepository repository) {
        this.repository = repository;
    }

    public MaterialRequirement confirm(Long id) {
        MaterialRequirement requirement = findForUpdate(id);
        requirement.confirm();
        return repository.save(requirement);
    }

    public MaterialRequirement cancel(Long id) {
        MaterialRequirement requirement = findForUpdate(id);
        requirement.cancel();
        return repository.save(requirement);
    }

    public MaterialRequirement issueItem(Long id, Long itemId, BigDecimal quantity) {
        MaterialRequirement requirement = findForUpdate(id);
        requirement.issueItem(itemId, quantity);
        return repository.save(requirement);
    }

    public MaterialRequirement cancelIssueItem(Long id, Long itemId, BigDecimal quantity) {
        MaterialRequirement requirement = findForUpdate(id);
        requirement.cancelIssueItem(itemId, quantity);
        return repository.save(requirement);
    }

    public MaterialRequirement recordScrap(Long id, Long itemId, BigDecimal quantity) {
        MaterialRequirement requirement = findForUpdate(id);
        requirement.recordScrap(itemId, quantity);
        return repository.save(requirement);
    }

    private MaterialRequirement findForUpdate(Long id) {
        if (id == null || id <= 0) {
            throw new IllegalArgumentException("Material requirement ID must be positive");
        }
        return repository.findByIdForUpdate(id)
                .orElseThrow(() -> new IllegalArgumentException("Material requirement not found: " + id));
    }
}
