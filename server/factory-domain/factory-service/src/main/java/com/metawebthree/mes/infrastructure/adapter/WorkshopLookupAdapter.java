package com.metawebthree.mes.infrastructure.adapter;

import com.metawebthree.digitaltwin.domain.entity.Workshop;
import com.metawebthree.digitaltwin.domain.repository.WorkshopRepository;
import com.metawebthree.mes.application.port.out.WorkshopLookupPort;
import org.springframework.stereotype.Component;

import java.util.Optional;

@Component
public class WorkshopLookupAdapter implements WorkshopLookupPort {

    private final WorkshopRepository workshopRepository;

    public WorkshopLookupAdapter(WorkshopRepository workshopRepository) {
        this.workshopRepository = workshopRepository;
    }

    @Override
    public Optional<Long> findWorkshopIdByCode(String workshopCode) {
        return workshopRepository.findByWorkshopCode(workshopCode).map(Workshop::getId);
    }
}
